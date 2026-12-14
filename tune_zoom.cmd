@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src;."
if not exist local mkdir local
".venv\Scripts\python.exe" -m benchmarks.tune_zoom > local\zoom-report.txt 2>&1
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pytest -q >> local\zoom-report.txt 2>&1
if errorlevel 1 goto fail
type local\zoom-report.txt
exit /b 0
:fail
echo Check local\zoom-report.txt
exit /b 1
