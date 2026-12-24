@echo off
REM QuantFin nightly agent — scheduled-task entry point (weekdays 18:30).
REM Registered in Windows Task Scheduler as "QuantFin Nightly Agent".
REM Runs ONLY if armed (python nightly_agent.py --enable); otherwise a no-op.
REM Flow when armed: refresh IB data (graceful if Gateway down) -> main.py
REM -> snapshot + digest into reports\nightly\. Never touches execution.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
if not exist .nightly mkdir .nightly
py -3.13 nightly_agent.py --run-if-enabled >> .nightly\scheduler.log 2>&1
