# src/models.py
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor


def get_model(name, params=None, random_state=None):
    # Ensure params is a dict
    params = params or {}
    # Remove any unsupported keys
    params = {k: v for k, v in params.items() if k != "type"}

    if name == "LinearRegression":
        return LinearRegression(**params)  # safe even if params={}
    elif name == "RandomForest":
        return RandomForestRegressor(random_state=random_state, n_jobs=-1, **params)
    elif name == "XGBoost":
        return XGBRegressor(random_state=random_state, **params)
    else:
        raise ValueError(f"Unknown model: {name}")
