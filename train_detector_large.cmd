@echo off
rem Train a larger plate detector on the CC BY 4.0 AUTO.RIA archive only. CPU, no downloads, nothing is uploaded.
rem Safe to stop with Ctrl+C or a reboot: run again to resume after the last finished epoch.
rem Optional: train_detector_large.cmd --size s   (faster, smaller network, own folder)
rem Writes local\detection-v4-m and local\detection-v4-m.log; the current detector is not modified.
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
".venv\Scripts\python.exe" -u -m training.train_detector_large %*
if errorlevel 1 goto failed
if not defined DETECTOR_NO_PAUSE pause
exit /b 0
:failed
echo Stopped. See the message above, then run this file again to resume.
if not defined DETECTOR_NO_PAUSE pause
exit /b 1