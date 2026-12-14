@echo off
cd /d "%~dp0"
set "OPENBLAS_NUM_THREADS=1"
set "PYTHONPATH=src;."
".venv\Scripts\python.exe" -u -m training.autoria_train %*
if errorlevel 1 (
 echo Training failed. Check the message above. Restart to resume.
 pause
 exit /b 1
)
echo Finished. See local\autoria for results.
pause
