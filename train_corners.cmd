@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src;.;local\cnn-deps"
set "OMP_NUM_THREADS=2"
".venv\Scripts\python.exe" -u -m training.fit_corners %*
if errorlevel 1 (
 echo Training interrupted. Restart to resume.
 pause
 exit /b 1
)
echo Finished. See local\corners for results.
pause
