import io
import logging
from contextlib import closing

import pandas as pd


from scoring.data import read_query, sql_name
from scoring.preprocess import KEY, normalize_listings


log = logging.getLogger(__name__)


def get_settings():
    from airflow.models import Variable

    settings = Variable.get('stayai_config', deserialize_json=True)
    for key in ['postgres_conn_id', 'aws_conn_id', 'bucket', 'model_key', 'features_key']:
        if not settings.get(key):
            raise ValueError(f'Заполни {key} в Airflow Variable stayai_config')
    return settings


def get_s3(settings):
    from airflow.providers.amazon.aws.hooks.s3 import S3Hook

    return S3Hook(aws_conn_id=settings['aws_conn_id']).get_conn()


def get_postgres(settings):
    from airflow.providers.postgres.hooks.postgres import PostgresHook

    return PostgresHook(postgres_conn_id=settings['postgres_conn_id']).get_conn()


def check_model():
    settings = get_settings()
    s3 = get_s3(settings)
    bucket = settings['bucket']
    artifacts = {}
    for name in ['model_key', 'features_key']:
        key = settings[name]
        metadata = s3.head_object(Bucket=bucket, Key=key)
        artifacts[name] = {'key': key, 'etag': metadata['ETag']}
        log.info('Артефакт S3: %s, ETag: %s', key, metadata['ETag'])
    return artifacts


def load_snapshot(run_id):
    settings = get_settings()
    snapshot = sql_name(settings.get('snapshot_table', 'final_project.smartscore_test_snapshot'))
    with closing(get_postgres(settings)) as connection:
        with connection.cursor() as cursor:
            cursor.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        columns = read_query(connection, f'SELECT * FROM {snapshot} LIMIT 0').columns
        date_column = settings.get('snapshot_date_column')
        if not date_column:
            date_column = next(
                (name for name in ['snapshot_date', 'inference_date', 'scrape_date', 'last_scraped', 'date']
                 if name in columns),
                None,
            )
        if date_column not in columns:
            raise ValueError(f'Укажи snapshot_date_column. Колонки среза: {list(columns)}')
        date_sql = sql_name(date_column)
        inference_date = read_query(connection, f'SELECT max({date_sql})::date FROM {snapshot}').iloc[0, 0]
        if pd.isna(inference_date):
            raise ValueError(f'Таблица {snapshot} пуста или все даты отсутствуют')
        id_column = settings.get(
            'snapshot_listing_id_column', 'listing_id' if 'listing_id' in columns else 'id'
        )
        if id_column not in columns:
            raise ValueError('Укажи имя ID в snapshot_listing_id_column')
        id_sql = sql_name(id_column)
        df = read_query(connection, f"""
            SELECT *, {id_sql}::text AS _stayai_listing_id
            FROM {snapshot}
            WHERE {date_sql}::date = %s
        """, (inference_date,))
    city_column = settings.get('snapshot_city_column', 'city')
    df['listing_id'] = df.pop('_stayai_listing_id')
    city_available = city_column in df.columns
    if city_available:
        df['city'] = df[city_column]
    else:
        df['city'] = 'unknown'
    df = normalize_listings(df)
    if df.empty or df.duplicated(KEY).any():
        raise ValueError('Срез пуст или содержит повторы city + listing_id за расчётную дату')
    prefix = settings.get('work_prefix', 'stayai/runs').rstrip('/')
    object_key = f'{prefix}/{inference_date}/{run_id}/snapshot.csv.gz'
    write_csv(settings, object_key, df)
    log.info('Срез на %s: %s строк, s3://%s/%s', inference_date, len(df), settings['bucket'], object_key)
    return {
        'date': str(inference_date), 'key': object_key, 'rows': len(df),
        'city_available': city_available,
    }


def write_csv(settings, key, df):
    buffer = io.BytesIO()
    df.to_csv(buffer, index=False, compression='gzip')
    get_s3(settings).put_object(Bucket=settings['bucket'], Key=key, Body=buffer.getvalue())


def read_csv(settings, key):
    response = get_s3(settings).get_object(Bucket=settings['bucket'], Key=key)
    with closing(response['Body']) as body:
        return pd.read_csv(io.BytesIO(body.read()), compression='gzip', dtype='string', keep_default_na=False, na_values=[''])


def read_artifact(s3, bucket, artifact):
    response = s3.get_object(
        Bucket=bucket, Key=artifact['key'], IfMatch=artifact['etag'],
    )
    with closing(response['Body']) as body:
        return body.read()


def save_predictions(result):
    settings = get_settings()
    table = sql_name(settings.get('prediction_table', 'public.smartscore_predict'))
    df = read_csv(settings, result['key'])
    if len(df) != result['rows'] or df.empty or df.duplicated(KEY).any():
        raise ValueError('Некорректный файл прогнозов')
    df['score'] = pd.to_numeric(df['score'], errors='coerce')
    if df[KEY].isna().any().any() or not df['score'].between(0, 1).all():
        raise ValueError('В прогнозах отсутствуют ключи или значения score вне [0, 1]')

    inference_date = result['date']
    rows = list(df[KEY + ['score']].assign(inference_date=inference_date).itertuples(index=False, name=None))
    with closing(get_postgres(settings)) as connection, connection:
        with connection.cursor() as cursor:
            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    city text NOT NULL,
                    listing_id text NOT NULL,
                    score double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
                    inference_date date NOT NULL,
                    PRIMARY KEY (inference_date, city, listing_id)
                )
            """)
            cursor.execute(f'LOCK TABLE {table} IN SHARE ROW EXCLUSIVE MODE')
            cursor.execute(f'SELECT COUNT(*) FROM {table} WHERE inference_date = %s', (inference_date,))
            count = cursor.fetchone()[0]
            if count:
                log.info('Дата %s уже есть в %s. Существующих строк: %s', inference_date, table, count)
                return count
            query = f"""
                INSERT INTO {table} (city, listing_id, score, inference_date)
                VALUES (%s, %s, %s, %s)
            """
            if hasattr(cursor, "mogrify"):
                from psycopg2.extras import execute_batch

                execute_batch(cursor, query, rows, page_size=1000)
            else:
                cursor.executemany(query, rows)
    log.info('Сохранено %s строк за %s в %s', len(rows), inference_date, table)
    return len(rows)
