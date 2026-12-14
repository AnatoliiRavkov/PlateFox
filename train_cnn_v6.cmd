@echo off
rem Hard-example fine-tune of the one-line UA OCR (v4 -> v6 candidate).
rem Safe to stop with Ctrl+C or a reboot: run again to resume after the last finished epoch.
rem Writes only local\cnn-v6 and local\cnn-v6.log; local\cnn-v4 is not modified.
rem Pass --pilot for a tiny check run (local\cnn-v6-pilot).
setlocal
cd /d "%~dp0"
set "CNN_DEPS=local\cnn-deps"
if not exist "local\cnn-deps\torch\__init__.py" set "CNN_DEPS=local\cnn-user-deps"
if not exist "%CNN_DEPS%\torch\__init__.py" (
  echo Missing training dependencies in local\cnn-deps. Run train_cnn.cmd once to install them.
  goto failed
)
set "PYTHONPATH=src;.;%CNN_DEPS%"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=2"
".venv\Scripts\python.exe" -u -m training.train_cnn_hard %* >> local\cnn-v6.log 2>&1
if errorlevel 1 goto failed
type local\cnn-v6.log | findstr /b /c:"Done." /c:"Candidate"
echo Finished. Details: local\cnn-v6\result.json
pause
exit /b 0
:failed
echo Training stopped or failed. See local\cnn-v6.log, then run this file again to resume.
pause
exit /b 1
