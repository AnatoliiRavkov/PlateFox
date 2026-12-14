@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src;.;local\cnn-deps"
set "OPENBLAS_NUM_THREADS=1"
".venv\Scripts\python.exe" -u -m training.train_ua1995 %*
exit /b %errorlevel%
