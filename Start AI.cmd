@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" -B "tools\official_ai\launcher.py"
  exit /b
)
py -3.14 -B "tools\official_ai\launcher.py"
if errorlevel 1 pause
