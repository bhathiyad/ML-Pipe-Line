@echo off
REM Starts MLflow UI (5000), FastAPI (8000) and Streamlit (8501) in separate windows.
cd /d "%~dp0"
start "MLflow UI" cmd /k ".venv\Scripts\activate.bat && mlflow ui --port 5000"
start "FastAPI" cmd /k ".venv\Scripts\activate.bat && uvicorn app.api:app --reload --port 8000"
start "Streamlit" cmd /k ".venv\Scripts\activate.bat && streamlit run app/streamlit_app.py --server.headless true"
echo MLflow UI : http://127.0.0.1:5000
echo FastAPI   : http://127.0.0.1:8000/docs
echo Streamlit : http://localhost:8501
