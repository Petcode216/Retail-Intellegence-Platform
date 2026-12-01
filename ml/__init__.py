"""
ml: the Retail Intelligence Platform's Python package (data pipeline, features, models).

Installed in editable mode by `uv sync` (see [tool.uv.build-backend] in pyproject.toml), so
`import ml...` works from the repo root, from tests/ and from notebooks/ without sys.path hacks.
Subpackages: pipeline (raw -> clean tables); features, segmentation, churn, clv,
recommendation, forecasting are added milestone by milestone (see .claude/plan.md).
"""
