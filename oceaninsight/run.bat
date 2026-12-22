@echo off
REM OceanInsight - start the server and open the landing page.
setlocal
cd /d "%~dp0"

if not exist ".venv\\Scripts\\python.exe" (
  echo [ERROR] .venv not found. Run setup.bat first.
  exit /b 1
)

echo Starting OceanInsight on http://127.0.0.1:8000 ...
echo Press Ctrl+C to stop.
REM The version in the address makes the browser fetch this page afresh after an update.
start "" "http://127.0.0.1:8000/?v=1.3.0"
call ".venv\\Scripts\\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
endlocal
