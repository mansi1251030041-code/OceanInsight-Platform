@echo off
REM OceanInsight - run the test suite.
setlocal
cd /d "%~dp0"
if not exist ".venv\\Scripts\\python.exe" (
  echo [ERROR] .venv not found. Run setup.bat first.
  exit /b 1
)
call ".venv\\Scripts\\python.exe" -m pytest tests -v
endlocal
