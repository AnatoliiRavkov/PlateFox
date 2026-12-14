@echo off
rem Time-bounded live stream soak test. Set the permitted stream first, in this window only:
rem   set PLATEFOX_SOAK_SOURCE=rtsp://user:password@camera/stream
rem Optional: set SOAK_HOURS=24 (max 48). Re-running starts a new log file; it never overwrites.
rem The URL, passwords and plate texts are not written to the log. Only counts and resources.
setlocal
cd /d "%~dp0"
if "%PLATEFOX_SOAK_SOURCE%"=="" (
  echo Set PLATEFOX_SOAK_SOURCE in this window first.
  exit /b 2
)
if "%SOAK_HOURS%"=="" set SOAK_HOURS=24
set PYTHONPATH=src;.
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set STAMP=%%t
if not exist local\live-soak mkdir local\live-soak
set OUT=local\live-soak\soak-%STAMP%.jsonl
echo Writing %OUT%
".venv\Scripts\python.exe" -m benchmarks.live_soak --hours %SOAK_HOURS% --out %OUT% --model ua-balanced --fps 5 > local\live-soak\soak-%STAMP%-summary.json
set CODE=%ERRORLEVEL%
type local\live-soak\soak-%STAMP%-summary.json
exit /b %CODE%
