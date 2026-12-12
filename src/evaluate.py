# src/evaluate.py
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    # `squared=False` was removed from mean_squared_error in newer scikit-learn,
    # so RMSE is computed as the square root of MSE.
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}
