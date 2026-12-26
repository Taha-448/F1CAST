@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Set up the virtual environment first. See README.md for the commands.
  pause
  exit /b 1
)
start "F1CAST" ".venv\Scripts\pythonw.exe" "predict.py"
