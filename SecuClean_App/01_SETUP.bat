@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "LOGDIR=%LOCALAPPDATA%\SecuClean"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
if not exist "%PY%" (
    py -3.12 -c "import struct; assert struct.calcsize('P') == 8" || goto nopy
    py -3.12 -m venv .venv || goto fail
)
"%PY%" -c "import sys,struct; assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8" || goto badenv
"%PY%" deploy_check.py --ready >nul 2>&1
if not errorlevel 1 goto done
 echo Installing dependencies. Internet access is required.
"%PY%" -m pip install --only-binary=:all: -r requirements.txt --log "%LOGDIR%\install.log" || goto fail
"%PY%" -m pip check || goto fail
"%PY%" deploy_check.py --mark || goto fail
:done
echo Setup complete. Run 02_RUN.bat.
pause
exit /b 0
:nopy
echo Install Python 3.12 x64 from python.org with the Python launcher enabled.
start "" "https://www.python.org/downloads/windows/"
goto fail
:badenv
echo Existing .venv is incompatible. Close SecuClean, rename .venv and run setup again.
:fail
echo Setup failed. See console and %LOGDIR%\install.log if present.
pause
exit /b 1
