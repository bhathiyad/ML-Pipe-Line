# src/train.py
# Trains every model listed in config/params.yaml, tracks each run in MLflow,
# and saves the best model (highest R2 on the test set) to models/best_model.pkl.
#
# Run from the project root:   python -m src.train
# or from inside src/:          python train.py
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import yaml
from mlflow.models import infer_signature

current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir))

from data_loader import load_data  # noqa: E402
from evaluate import evaluate_model  # noqa: E402
from models import get_model  # noqa: E402
from utils import (  # noqa: E402
    BEST_MODEL_PATH, CONFIG_PATH, MLFLOW_ARTIFACT_ROOT, MLFLOW_TRACKING_URI,
    MODELS_DIR, set_seed,
)


def _setup_experiment(name):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=MLFLOW_ARTIFACT_ROOT)
    mlflow.set_experiment(name)


def train(config_path=None):
    config_path = Path(config_path) if config_path else CONFIG_PATH
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    set_seed(config["random_seed"])
    X_train, X_test, y_train, y_test = load_data(config_path)
    _setup_experiment(config["experiment_name"])

    best_model, best_r2, best_name, best_run_id = None, -999, None, None
    MODELS_DIR.mkdir(exist_ok=True)

    for name, params in config["models"].items():
        # Ensure params is dict for logging
        safe_params = dict(params) if params else {}
        safe_params.pop("type", None)

        with mlflow.start_run(run_name=name) as run:
            model = get_model(name, params, random_state=config["random_seed"])
            model.fit(X_train, y_train)
            metrics = evaluate_model(model, X_test, y_test)

            mlflow.log_param("model_name", name)
            mlflow.log_params(safe_params)
            mlflow.log_params({"test_size": config["test_size"],
                               "random_seed": config["random_seed"]})
            mlflow.log_metrics(metrics)

            signature = infer_signature(X_test, model.predict(X_test))
            log_kwargs = dict(name=name, signature=signature,
                              input_example=X_test.head(3))
            if name == "XGBoost":
                # XGBoost has its own MLflow flavor (native .ubj format)
                mlflow.xgboost.log_model(model, **log_kwargs)
            else:
                # Newer MLflow saves sklearn models with skops, which refuses
                # tree internals unless they are listed as trusted. We trained
                # this model ourselves, so it is safe to trust them.
                mlflow.sklearn.log_model(
                    model, skops_trusted_types=["sklearn.tree._tree.Tree"],
                    **log_kwargs,
                )

            print(f"{name}: R2={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}, "
                  f"MAE={metrics['MAE']:.4f}")

            if metrics["R2"] > best_r2:
                best_model, best_r2 = model, metrics["R2"]
                best_name, best_run_id = name, run.info.run_id

    joblib.dump(best_model, BEST_MODEL_PATH)
    # Tag the winning run so it is easy to find in the MLflow UI
    with mlflow.start_run(run_id=best_run_id):
        mlflow.set_tag("best_model", "true")

    print(f"Best model: {best_name} (R2={best_r2:.3f}) saved to {BEST_MODEL_PATH}")
    return best_name, best_r2


if __name__ == "__main__":
    train()
