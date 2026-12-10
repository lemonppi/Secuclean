@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set "LOGDIR=%LOCALAPPDATA%\SecuClean"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
if not exist .venv\Scripts\python.exe (
 echo Run 01_SETUP.bat first.
 pause
 exit /b 1
)
.venv\Scripts\python.exe deploy_check.py > "%LOGDIR%\environment.log" 2>&1
.venv\Scripts\python.exe -m pip check >> "%LOGDIR%\environment.log" 2>&1
type "%LOGDIR%\environment.log"
echo Log: %LOGDIR%\environment.log
pause
