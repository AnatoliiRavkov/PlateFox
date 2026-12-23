@echo off
rem Train a small-format OCR for red Ukrainian transit plates (12 AB 3456, T1 AB 2345), about 20 minutes on an idle CPU.
rem Everything stays on this computer, nothing is uploaded.
rem Safe to stop with Ctrl+C or a reboot: run again to resume after the last finished epoch.
rem Writes local\transit-v2 and local\transit-v2.log; other models are not modified.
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
".venv\Scripts\python.exe" -u -m training.train_transit --epochs 3
if errorlevel 1 goto failed
if not defined TRANSIT_NO_PAUSE pause
exit /b 0
:failed
echo Stopped. See the message above, then run this file again to resume.
if not defined TRANSIT_NO_PAUSE pause
exit /b 1
