@echo off
echo ============================================
echo    Caption App - Build Executable
echo ============================================
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python from https://python.org
    pause
    exit /b 1
)

echo Installing/Updating PyInstaller...
pip install pyinstaller --upgrade

echo.
echo Building executable...
echo This may take 5-10 minutes...
echo.

python build_exe.py

echo.
pause
