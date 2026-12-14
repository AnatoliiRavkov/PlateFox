@echo off
cd /d "%~dp0"
setlocal
set "PYTHONPATH=src;.;local\cnn-deps"
set "OMP_NUM_THREADS=2"
".venv\Scripts\python.exe" -u -m training.train_detector --v2 %*
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -u -m benchmarks.detector_v2 %*
if errorlevel 1 goto failed
echo Finished. See local\detection-v2 for results.
pause
exit /b 0
:failed
echo Interrupted. Read the error above. Restart to resume.
pause
exit /b 1
