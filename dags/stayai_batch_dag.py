from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.task_group import TaskGroup

from scoring.batch import check_model, load_snapshot, save_predictions
from scoring.inference import predict


with DAG(
    dag_id='stayai_smartscore_batch',
    start_date=pendulum.datetime(2026, 1, 1, tz='UTC'),
    schedule='0 3 1 * *',
    catchup=False,
    max_active_runs=1,
    default_args={
        'owner': 'student',
        'retries': 1,
        'retry_delay': timedelta(minutes=1),
        'execution_timeout': timedelta(minutes=45),
    },
    tags=['stayai', 'smartscore'],
) as dag:
    check = PythonOperator(task_id='check_model', python_callable=check_model)

    with TaskGroup('load_data') as load_data:
        snapshot = PythonOperator(
            task_id='load_snapshot', python_callable=load_snapshot,
            op_kwargs={'run_id': '{{ run_id }}'},
        )

    with TaskGroup('inference') as inference:
        scores = PythonOperator(
            task_id='predict', python_callable=predict,
            op_kwargs={'snapshot': snapshot.output, 'artifacts': check.output},
        )
        save = PythonOperator(
            task_id='save_predictions', python_callable=save_predictions,
            op_kwargs={'result': scores.output},
        )

    check >> load_data >> inference
    scores >> save
