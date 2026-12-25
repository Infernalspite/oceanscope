"""Record every training run in MLflow (a local SQLite file)."""

import math

from oceandata.runner import ROOT


def log_run(experiment: str, name: str, parameters: dict, metrics: dict) -> None:
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name):
        mlflow.log_params({k: str(v)[:500] for k, v in parameters.items()})
        mlflow.log_metrics({k.replace(":", "/"): float(v) for k, v in metrics.items() if math.isfinite(v)})
