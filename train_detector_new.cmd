@echo off
rem Fine-tune the plate detector on the old AUTO.RIA archive plus new 2026-06-04 frames. Two steps:
rem 1. read about 3.3 GB from nomeroff.net.ua; small gray copies are kept, about 1.3 GB on drive D;
rem 2. train on the CPU. Nothing is uploaded.
rem Safe to stop with Ctrl+C or a reboot: run again to resume.
rem train_detector_new.cmd --old-only trains only on the older CC BY 4.0 archive (local\detection-v3-old).
rem Writes local\detection-v3 and local\detection-v3.log; the current detector is not modified.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "CNN_DEPS=local\cnn-deps"
if not exist "local\cnn-deps\torch\__init__.py" set "CNN_DEPS=local\cnn-user-deps"
if not exist "%CNN_DEPS%\torch\__init__.py" (
  echo Missing training dependencies in local\cnn-deps. Run train_cnn.cmd once to install them.
  goto failed
)
set "NEW_FRAMES=local\detection-new"
if exist D:\ set "NEW_FRAMES=D:\platefox-detection"
set "PYTHONUTF8=1"
set "PYTHONWARNINGS=ignore"
set "PYTHONPATH=src;.;%CNN_DEPS%"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=2"
".venv\Scripts\python.exe" -u -m training.detector_new --folder "%NEW_FRAMES%"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -u -m training.train_detector_new --new "%NEW_FRAMES%" %*
if errorlevel 1 goto failed
if not defined DETECTOR_NO_PAUSE pause
exit /b 0
:failed
echo Stopped. See the message above, then run this file again to resume.
if not defined DETECTOR_NO_PAUSE pause
exit /b 1
