@echo off
REM QuantFin health check — double-click any time (safe, read-only).
REM Full status readout: Gateway connection + NAV, positions, today's fills,
REM pending proposals & approvals, kill switch, nightly agent. Changes nothing.
title QuantFin Health Check
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
py -3.13 health_check.py
echo.
pause
