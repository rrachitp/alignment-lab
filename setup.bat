@echo off
REM One-time setup: creates a virtual environment and installs dependencies.
REM PyTorch from PyPI is the CPU build on Windows. For an NVIDIA GPU, run afterwards:
REM   .venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu124
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -m venv .venv || goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :error
pip install -e . --no-deps || goto :error
echo.
echo Setup complete. Start the app with run.bat
pause
exit /b 0
:error
echo Setup failed. Make sure Python 3.10+ is installed and on PATH.
pause
exit /b 1
