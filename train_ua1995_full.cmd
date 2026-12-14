@echo off
setlocal
cd /d "%~dp0"
if not exist "local\ua1995\full" mkdir "local\ua1995\full"
set "PYTHONPATH=src;.;local\cnn-deps"
set "OPENBLAS_NUM_THREADS=1"
set "PYTHONIOENCODING=utf-8"
echo PlateVision UA-1995 full training, 10 epochs. Restart this file to resume.
powershell.exe -NoProfile -Command "& { & '.\.venv\Scripts\python.exe' -u -m training.train_ua1995 --full --epochs 10 2>&1 | Tee-Object -FilePath 'local\ua1995\full\train.log' -Append; if ($LASTEXITCODE -ne 0) { exit 1 }; & '.\.venv\Scripts\python.exe' -u -m benchmarks.ua1995 --manifest local/ua1995/full/ocr.json 2>&1 | Tee-Object -FilePath 'local\ua1995\full\train.log' -Append; exit $LASTEXITCODE }"
if errorlevel 1 (
 echo Failed. Check local\ua1995\full\train.log and restart to resume.
 pause
 exit /b 1
)
echo Done. Model and log in local\ua1995\full
pause
