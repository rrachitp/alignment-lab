@echo off
REM Build a standalone Windows app into dist\AlignmentLab\AlignmentLab.exe
cd /d "%~dp0"
call .venv\Scripts\activate.bat || (echo Run setup.bat first & exit /b 1)
pip install pyinstaller
pyinstaller --noconfirm --clean --windowed --name AlignmentLab ^
  --icon assets\icon.ico ^
  --paths src ^
  --collect-submodules alignlab ^
  launcher.py || exit /b 1
echo.
echo Built: dist\AlignmentLab\AlignmentLab.exe
pause
