import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from scoring.batch import get_s3, get_settings, read_artifact, read_csv, write_csv
from scoring.preprocess import KEY, make_features


log = logging.getLogger(__name__)


def predict(snapshot, artifacts):
    from catboost import CatBoostClassifier

    settings = get_settings()
    df = read_csv(settings, snapshot['key'])
    if len(df) != snapshot['rows']:
        raise ValueError('Число строк среза не совпало с метаданными')

    s3 = get_s3(settings)
    bucket = settings['bucket']
    config = json.loads(read_artifact(s3, bucket, artifacts['features_key']))
    if 'city' in config['features'] and not snapshot.get('city_available', False):
        raise ValueError('В срезе нет города. Укажи артефакты модели из artifacts/stayai_batch.')
    features = make_features(df, config['features'], config['categorical_features'])

    with TemporaryDirectory() as directory:
        path = Path(directory) / 'stayai_catboost.cbm'
        path.write_bytes(read_artifact(s3, bucket, artifacts['model_key']))
        model = CatBoostClassifier()
        model.load_model(str(path))

    expected_categories = [model.feature_names_[i] for i in model.get_cat_feature_indices()]
    if model.feature_names_ != list(features.columns) or expected_categories != config['categorical_features']:
        raise ValueError('Модель и JSON содержат разные наборы признаков')

    scores = model.predict_proba(features)[:, list(model.classes_).index(1)]
    result = df[KEY].assign(score=scores)
    if not result['score'].between(0, 1).all():
        raise ValueError('Некорректные значения score')

    key = snapshot['key'].rsplit('/', 1)[0] + '/predictions.csv.gz'
    write_csv(settings, key, result)
    log.info('Модель %s, прогнозов %s, файл %s', artifacts['model_key']['key'], len(result), key)
    return {'date': snapshot['date'], 'key': key, 'rows': len(result)}
