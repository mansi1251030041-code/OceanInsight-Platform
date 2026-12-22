@echo off
REM OceanInsight - first-time setup for Windows 10/11 (PowerShell or cmd).
setlocal
cd /d "%~dp0"
echo.
echo ===============================================================
echo  OceanInsight setup
echo ===============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python was not found on PATH.
  echo         Install Python 3.10 or newer from https://www.python.org/downloads/
  echo         and tick "Add python.exe to PATH" during installation.
  exit /b 1
)

python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if errorlevel 1 (
  echo [ERROR] Python 3.10 or newer is required.
  python --version
  exit /b 1
)

if not exist ".venv" (
  echo [1/4] Creating virtual environment .venv ...
  python -m venv .venv
  if errorlevel 1 exit /b 1
) else (
  echo [1/4] Virtual environment .venv already exists.
)

echo [2/4] Installing dependencies ...
call ".venv\\Scripts\\python.exe" -m pip install --upgrade pip
call ".venv\\Scripts\\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo [ERROR] Dependency installation failed.
  exit /b 1
)

if not exist ".env" (
  echo [3/4] Creating .env from .env.example ...
  copy /y ".env.example" ".env" >nul
) else (
  echo [3/4] .env already exists - leaving it untouched.
)

echo [4/4] Initialising the database ...
call ".venv\\Scripts\\python.exe" -m backend.init_db
if errorlevel 1 (
  echo [ERROR] Database initialisation failed.
  exit /b 1
)

echo.
echo Setup complete. Run "run.bat" to start OceanInsight.
echo.
endlocal
