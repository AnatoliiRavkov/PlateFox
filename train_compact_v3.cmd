@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src;.;local\cnn-deps;local\cnn-user-deps"
set "OMP_NUM_THREADS=2"
set "OPENBLAS_NUM_THREADS=1"
".venv\Scripts\python.exe" -u -m training.train_compact --adverse
exit /b %errorlevel%
