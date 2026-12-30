@echo off
setlocal
python -B "%~dp0src\simulation\migrate.py" %*
set "rc=%errorlevel%"
if "%rc%"=="0" (echo OK) else (echo FAILED - check the message above)
if "%~1"=="" pause
exit /b %rc%
