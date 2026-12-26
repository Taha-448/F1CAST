@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0.venv-dashboard\Scripts\pythonw.exe" (
  echo The F1CAST dashboard environment is missing in "%~dp0".
  echo Follow the dashboard setup in README.md.
  pause
  exit /b 1
)
start "F1CAST" "%~dp0.venv-dashboard\Scripts\pythonw.exe" "%~dp0launch_dashboard.py"
