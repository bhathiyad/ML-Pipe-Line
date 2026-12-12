# Week11 – End-to-end ML pipeline: MLflow → FastAPI → Streamlit

MSc AI Engineering, Tutorial 11 (Model Deployment). Predicts California median
house values (scikit-learn California Housing dataset) with three models. Each
run is tracked in MLflow, the best model (by R²) is saved with joblib, and it is
served through a FastAPI endpoint and a Streamlit web app.

| Tool | Role |
|---|---|
| Python virtual environment | Isolated place for the project's packages |
| scikit-learn / XGBoost | Create the ML models |
| MLflow | Record book for the experiments |
| joblib | Saves the trained model for later use |
| FastAPI | Interface between the model and other applications |
| Streamlit | Simple interactive web app on top of the model |

## Project structure

```
Week11/
├── app/
│   ├── api.py              # FastAPI /predict endpoint
│   └── streamlit_app.py    # Streamlit UI + MLflow run summary
├── config/
│   └── params.yaml         # experiment name, seed, split, model hyper-parameters
├── data/                   # offline copy of the dataset is cached here
├── models/
│   └── best_model.pkl      # best model, written by train.py
├── src/
│   ├── data_loader.py      # load + train/test split
│   ├── models.py           # model factory
│   ├── train.py            # trains, logs to MLflow, saves best model
│   ├── evaluate.py         # RMSE / MAE / R²
│   └── utils.py            # paths, seeding, save helper
├── requirements.txt
├── LICENSE (MIT)
└── README.md
```

## Setup

```bash
python -m venv .venv
# Windows (PowerShell):   .venv\Scripts\Activate.ps1
# Linux / macOS / Codespaces:  source .venv/bin/activate
pip install -r requirements.txt
```

## Windows shortcuts

- `run_pipeline.bat` – creates `.venv`, installs requirements, trains (log in `setup_log.txt`)
- `start_services.bat` – starts the MLflow UI, FastAPI and Streamlit in separate windows

## Run the whole pipeline (from the project root)

```bash
# 1. Train all models, log them to MLflow, save the best one
python -m src.train

# 2. MLflow UI  -> http://127.0.0.1:5000
mlflow ui

# 3. FastAPI    -> http://127.0.0.1:8000/docs
uvicorn app.api:app --reload

# 4. Streamlit  -> http://localhost:8501
streamlit run app/streamlit_app.py
```

Example request to the API:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41,"AveRooms":6.98,"AveBedrms":1.02,"Population":322,"AveOccup":2.56,"Latitude":37.88,"Longitude":-122.23}'
```

## Results (test set, 20 % split, seed 42)

| Model | R² | RMSE | MAE |
|---|---|---|---|
| LinearRegression | 0.576 | 0.746 | 0.533 |
| RandomForest | 0.792 | 0.522 | 0.346 |
| **XGBoost** (best) | **0.846** | **0.450** | **0.294** |

RMSE and MAE are in units of 100,000 USD.

## Changes from the tutorial handout

The handout code was kept, with these fixes so it runs on current library versions and from any folder:

- **Paths**: every file resolves `config/`, `models/` and the MLflow store from the project root, so `python -m src.train`, `cd src && python train.py`, `uvicorn app.api:app` and `cd app && uvicorn api:app` all work. (The handout saved to `models/best_model.pkl` but the API and Streamlit app loaded `../best_model.pkl`.)
- **MLflow store**: tracking is pinned to `mlflow.db` + `mlruns/` in the project root (MLflow 3.x defaults to a SQLite file in the current folder), so `mlflow ui` started from the root shows every run.
- **MLflow 3.x model logging**: uses `name=` instead of the old positional artifact path, logs a signature and input example, logs XGBoost with the `mlflow.xgboost` flavor, and lists `sklearn.tree._tree.Tree` as trusted for the skops format (otherwise logging the Random Forest fails).
- **evaluate.py**: `mean_squared_error(..., squared=False)` was removed from scikit-learn, so RMSE = `sqrt(MSE)`; MAE added. `train.py` now uses `evaluate_model`.
- **Reproducibility**: `random_state` passed to RandomForest and XGBoost; the best run is tagged `best_model=true` in MLflow.
- **API**: the request body is a typed Pydantic model with the 8 named features, so the feature order cannot be wrong and invalid input returns 422. Added a `GET /` health check.
- **Data**: the dataset is cached to `data/california_housing.csv` and used as a fallback when offline.
