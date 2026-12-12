@echo off
REM Creates .venv, installs requirements and trains the models.
REM Output is also written to setup_log.txt.
cd /d "%~dp0"
set PY=python
where python >nul 2>&1 || set PY=py -3
call :main > setup_log.txt 2>&1
type setup_log.txt
echo.
echo Finished. Press any key to close.
pause >nul
exit /b

:main
echo ==== Tools ====
%PY% --version
where git
where gh
if not exist .venv (
  echo ==== Creating .venv ====
  %PY% -m venv .venv
)
call .venv\Scripts\activate.bat
echo ==== Installing requirements ====
python -m pip install --upgrade pip -q
pip install -r requirements.txt -q
echo ==== Training ====
python -m src.train
echo ==== PIPELINE_DONE exit=%ERRORLEVEL% ====
exit /b
