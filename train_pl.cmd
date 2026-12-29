@echo off
rem Train a reader for Polish plates on real AUTO.RIA plates of European countries (CC BY 4.0). Two steps:
rem 1. read about 11 GB from nomeroff.net.ua; only small copies are kept, about 200 MB on drive C;
rem 2. train on the CPU. Nothing is uploaded.
rem Safe to stop with Ctrl+C or a reboot: run again to resume.
rem Writes local\eu-plates, local\pl-v1 and local\pl-v1.log; other models are not modified.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "CNN_DEPS=local\cnn-deps"
if not exist "local\cnn-deps\torch\__init__.py" set "CNN_DEPS=local\cnn-user-deps"
if not exist "%CNN_DEPS%\torch\__init__.py" (
  echo Missing training dependencies in local\cnn-deps. Run train_cnn.cmd once to install them.
  goto failed
)
set "PYTHONUTF8=1"
set "PYTHONWARNINGS=ignore"
set "PYTHONPATH=src;.;%CNN_DEPS%"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=2"
".venv\Scripts\python.exe" -u -m training.pl_data
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -u -m training.train_pl
if errorlevel 1 goto failed
if not defined PL_NO_PAUSE pause
exit /b 0
:failed
echo Stopped. See the message above, then run this file again to resume.
if not defined PL_NO_PAUSE pause
exit /b 1
