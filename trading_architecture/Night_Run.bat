@echo off
REM QuantFin — manual nightly trigger (the human's button).
REM Double-click on evenings the PC was off at 18:30, or anytime you want
REM fresh data + signals now. Offers to launch IB Gateway if it's down.
title QuantFin Night Run
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
py -3.13 night_run.py %*
echo.
pause
