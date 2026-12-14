@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src;."
set "OMP_NUM_THREADS=2"
set "OPENBLAS_NUM_THREADS=1"
set "PY=.venv\Scripts\python.exe"
"%PY%" -u -m training.compact_data || exit /b 1
set "PYTHONPATH=src;.;local\cnn-deps;local\cnn-user-deps"
"%PY%" -u -m training.train_compact || exit /b 1
set "PYTHONPATH=src;."
"%PY%" -u -m benchmarks.compare_compact || exit /b 1
"%PY%" -m pytest -q
