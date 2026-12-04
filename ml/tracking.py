"""
tracking: one place that configures MLflow, so every training script logs runs the same way.

Where it sits:  ml/<model>/train.py -> THIS (start_run) -> MLflow (sqlite mlflow.db + mlruns/)
Inputs:         experiment name, run name, params dict, optional data file to fingerprint
Outputs:        an active MLflow run (context manager); runs viewable with
                `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`
Concepts:       experiment tracking, run = (params, metrics, artifacts, tags), data versioning
                by content hash, reproducibility
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

# MLflow prints a hint about LLM tracing on import; irrelevant here, so silence it.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402  (must come after the env var above)

# Absolute paths anchored at the repo root, so runs land in the same store no matter which
# directory a script or notebook runs from. Both paths are gitignored (D10, D22).
REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{REPO_ROOT / 'mlflow.db'}"
ARTIFACT_ROOT = REPO_ROOT / "mlruns"


def file_hash(path: Path | str, n_chars: int = 12) -> str:
    """Content fingerprint of a data file (SHA-256 prefix).

    Logged with every run as the 'data version': if two runs show different hashes, they were
    trained on different data, even if the file name is the same.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):  # 1 MB chunks: constant memory
            digest.update(chunk)
    return digest.hexdigest()[:n_chars]


def git_commit() -> str:
    """Current commit hash (short), or 'unknown' outside a git checkout."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def setup_experiment(name: str) -> str:
    """Point MLflow at the local store and return the experiment id (created if missing).

    The artifact location is set explicitly on creation; otherwise MLflow picks a default
    relative to the current directory, and artifacts would scatter across folders.
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        exp_id = mlflow.create_experiment(name, artifact_location=(ARTIFACT_ROOT / name).as_uri())
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


@contextmanager
def start_run(experiment: str, run_name: str, params: dict | None = None,
              data_path: Path | str | None = None, tags: dict | None = None):
    """Open a run with the standard metadata already logged.

    Usage:
        with start_run("churn", "lightgbm", params={...}, data_path=SNAPSHOTS_PATH) as run:
            mlflow.log_metric("roc_auc_val", 0.81)
    """
    setup_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"git_commit": git_commit(), **(tags or {})})
        if data_path is not None:
            mlflow.log_param("data_hash", file_hash(data_path))
            mlflow.log_param("data_path", str(data_path))
        if params:
            # MLflow params are strings with a length limit; stringify lists/tuples explicitly.
            mlflow.log_params({k: (",".join(map(str, v)) if isinstance(v, (list, tuple)) else v)
                               for k, v in params.items()})
        yield run
