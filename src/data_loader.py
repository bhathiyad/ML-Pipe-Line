# src/data_loader.py
from pathlib import Path

import pandas as pd
import yaml
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "params.yaml"
LOCAL_CSV = Path(__file__).resolve().parent.parent / "data" / "california_housing.csv"


def _load_frame():
    """California Housing as a DataFrame (8 features + MedHouseVal target).

    Downloads with scikit-learn (cached after the first run). If there is no
    internet, falls back to data/california_housing.csv when that file exists.
    """
    try:
        data = fetch_california_housing(as_frame=True)
        df = data.frame
        if not LOCAL_CSV.exists():  # keep an offline copy in data/
            LOCAL_CSV.parent.mkdir(exist_ok=True)
            df.to_csv(LOCAL_CSV, index=False)
        return df
    except Exception:
        if LOCAL_CSV.exists():
            return pd.read_csv(LOCAL_CSV)
        raise


def load_data(config_path=DEFAULT_CONFIG):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    df = _load_frame()
    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    return train_test_split(
        X, y, test_size=config["test_size"], random_state=config["random_seed"]
    )
