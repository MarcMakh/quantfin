@echo off
title Quant Trading System - Desktop App
cd /d "%~dp0"

echo.
echo  =========================================
echo   QUANT TRADING SYSTEM - DESKTOP APP
echo  =========================================
echo.
echo  Opens the dashboard in a native desktop window,
echo  using the latest cache (fast - the nightly agent
echo  keeps it fresh every evening).
echo.
echo  Tips:
echo    launch_app.bat            open the app (seconds)
echo    launch_app.bat --refresh  rebuild the pipeline first (a few minutes)
echo.

py -3.13 run_app.py %*

pause
