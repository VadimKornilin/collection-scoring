from datetime import datetime
from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator

with DAG(
    "collection_scoring",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "dummy": Param(False, type="boolean"),
        "baseline": Param(False, type="boolean"),
    },
) as dag:
    previous = None
    for step in ("prepare", "train", "evaluate", "validate", "publish"):
        task = BashOperator(
            task_id=step,
            cwd="/project",
            append_env=True,
            env={"COMMAND": "airflow collection_scoring {{ run_id }}"},
            bash_command="/opt/scoring/bin/python -m pipeline.run --step "
            + step
            + " --id dag-{{ dag_run.id }} {% if params.dummy %}--dummy{% elif params.baseline %}--baseline{% endif %}",
        )
        if previous:
            previous >> task
        previous = task
