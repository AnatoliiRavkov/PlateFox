@echo off
rem Publish the CC BY 4.0 Ukrainian weights as GitHub release ua-models-v1.
rem Requires GitHub CLI (winget install GitHub.cli) and "gh auth login" done by you.
rem Never overwrites: stops if the release already exists.
setlocal
cd /d "%~dp0"
set REPO=AnatoliiRavkov/PlateFox
set DIR=local\ua-models-v1
where gh >nul 2>nul || (echo Install GitHub CLI first: winget install GitHub.cli & exit /b 2)
gh release view ua-models-v1 -R %REPO% >nul 2>nul && (echo Release ua-models-v1 already exists. Nothing changed. & exit /b 3)
set PYTHONPATH=src;.
".venv\Scripts\python.exe" -m benchmarks.hub_release_check --mirror %DIR% || (echo Local check failed & exit /b 4)
gh release create ua-models-v1 -R %REPO% --target main --latest=false --title "PlateFox UA models v1 (CC BY 4.0)" --notes-file %DIR%\RELEASE_NOTES.md ^
  %DIR%\platefox-ua-detector-v1.onnx %DIR%\platefox-ua-modern-v1.onnx %DIR%\platefox-ua-legacy-v1.onnx ^
  %DIR%\platefox-ua-compact-v1.onnx %DIR%\platefox-ua-fields-v1.onnx %DIR%\NOTICE.txt %DIR%\ua-hub.json || exit /b 5
echo Published. Now checking HTTPS downloads from an empty cache:
".venv\Scripts\python.exe" -m benchmarks.hub_release_check
