@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH="
set "CNN_DEPS=local\cnn-deps"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=2"
if not exist "local\cnn-deps\torch\__init__.py" set "CNN_DEPS=local\cnn-user-deps"
if not exist "%CNN_DEPS%\torch\__init__.py" (
  ".venv\Scripts\python.exe" -I -m pip install --disable-pip-version-check --only-binary=:all: --find-links local --target "%CNN_DEPS%" torch==2.8.0
  if errorlevel 1 goto failed
)
set "PYTHONPATH=src;.;%CNN_DEPS%"
".venv\Scripts\python.exe" -u -m training.train_cnn %*
if errorlevel 1 goto failed
echo Finished. See result.json in the folder printed above.
pause
exit /b 0
:failed
echo Training failed. Check the message and restart to resume.
pause
exit /b 1
