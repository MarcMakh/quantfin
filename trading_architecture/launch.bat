@echo off
title Quant Trading System Launcher
cd /d "%~dp0"

echo.
echo  =========================================
echo   QUANTITATIVE TRADING SYSTEM
echo  =========================================
echo.

echo  [1/2] Running pipeline (main.py)...
echo  This takes 1-3 minutes. Please wait.
echo.
python main.py

echo.
echo  =========================================
echo   Pipeline complete. Launching dashboard.
echo  =========================================
echo.

echo  [2/2] Opening dashboard at http://localhost:8501
echo  Press Ctrl+C to stop the dashboard when done.
echo.
streamlit run dashboard.py

pause
