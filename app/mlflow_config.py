# app/mlflow_config.py
# Re-exports from the root mlflow_config for import convenience.
from mlflow_config import log_run, MLFLOW_TRACKING_URI, EXPERIMENT_NAME, MODEL_VERSION

__all__ = ["log_run", "MLFLOW_TRACKING_URI", "EXPERIMENT_NAME", "MODEL_VERSION"]
