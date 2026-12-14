@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src;.;local\cnn-deps"
set "OMP_NUM_THREADS=2"
".venv\Scripts\python.exe" -u -m training.train_detector %*
if errorlevel 1 (
 echo Training interrupted. Restart to resume.
 pause
 exit /b 1
)
echo Finished. See local\detection for v1 or local\detection-v2 for v2.
pause
