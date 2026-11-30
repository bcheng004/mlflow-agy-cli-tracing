"""MLflow Tracing integration for Antigravity (agy) CLI."""

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

__version__ = "0.1.0"
