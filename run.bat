@echo off
REM Launch Alignment Lab (run setup.bat once first).
cd /d "%~dp0"
if not exist .venv\Scripts\pythonw.exe (
  echo Virtual environment not found - running setup first...
  call setup.bat
)
start "" .venv\Scripts\pythonw.exe launcher.py %*
