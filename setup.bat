@echo off
rem One-time setup for Affinitea: private Python environment + shortcut.
rem Re-run it any time (e.g. after moving this folder).  "setup.bat /quiet" skips the pause.
setlocal
cd /d "%~dp0"
set "APPDIR=%LOCALAPPDATA%\NEF2TIF"
set "VENV=%APPDIR%\venv"
echo Setting up Affinitea (environment in "%APPDIR%") ...

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3.10 or newer is required: https://www.python.org/downloads/
  goto :fail
)

if not exist "%VENV%\Scripts\python.exe" (
  echo Creating Python environment ...
  %PY% -m venv "%VENV%" || goto :fail
)
echo Installing components ...
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements-dev.txt || goto :fail
"%VENV%\Scripts\python.exe" -m nef2tif._install || goto :fail
echo.
echo Done.  Double-click "Affinitea" in this folder to start.
if /i not "%~1"=="/quiet" pause
exit /b 0

:fail
echo.
echo Setup failed - see the messages above.
if /i not "%~1"=="/quiet" pause
exit /b 1
