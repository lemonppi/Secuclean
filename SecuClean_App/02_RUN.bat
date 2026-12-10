@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe goto setup
.venv\Scripts\python.exe deploy_check.py --ready >nul 2>&1
if errorlevel 1 goto setup
set PYTHONUTF8=1
.venv\Scripts\python.exe launcher.py
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo Startup failed. Check %%LOCALAPPDATA%%\SecuClean\startup.log.
pause
exit /b %RC%
:setup
echo Run 01_SETUP.bat first, then run this file again.
pause
exit /b 1
