# Sales revenue prediction MLOps

Run `src/data_registration.py`, `src/data_preparation.py`, `src/model_training.py`, and `deployment/deploy.py` in order. GitHub Actions automates the same sequence on main.

Required Actions secret: `HF_TOKEN` (Hugging Face write token).
Required Actions variables: `HF_DATASET_REPO`, `HF_MODEL_REPO`, `HF_SPACE_REPO` (each in `username/repository` format).

Upload your **real complete dataset** to `data/sales_data.csv` before the first workflow run. The repository does not include synthetic training data.

The data is cross-sectional. This predicts product-store total sales, not weekly/monthly time-series forecasts. Holdout test metrics are stored in `artifacts/metrics.json` after a successful run.

Public Hugging Face model repository is assumed. If private, configure an HF_TOKEN Space secret and consider access restrictions.
