# src/utils.py
# For logging, seeding, reproducibility and shared project paths.
import os
import random
from pathlib import Path

import joblib
import numpy as np

# Project root = the folder that contains config/, src/, app/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "params.yaml"
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"

# MLflow stores run data in mlflow.db and model files in mlruns/, both in the
# project root, so `mlflow ui` started from the project root sees every run
# no matter which folder train.py was started from.
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_ARTIFACT_ROOT = (PROJECT_ROOT / "mlruns").as_uri()

# Feature order the model was trained on (same as fetch_california_housing)
FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_model(model, path):
    joblib.dump(model, path)
