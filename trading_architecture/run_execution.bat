@echo off
REM QuantFin paper execution — scheduled-task entry point (weekdays 15:45,
REM during market hours). Registered as "QuantFin Paper Execution".
REM Runs execution_engine.py --send: loads config.EXECUTION (armed for PAPER;
REM real money requires two more deliberate config flips + a test edit).
REM Safety rails active every run: HALT_TRADING kill-switch file, per-name
REM 20% cap, gross 100% cap, 0.5%-NAV churn guard, $25k fat-finger clip.
REM Trades the signals from the previous evening's pipeline run.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
if not exist .nightly mkdir .nightly
py -3.13 execution_engine.py --send >> .nightly\execution_scheduler.log 2>&1
