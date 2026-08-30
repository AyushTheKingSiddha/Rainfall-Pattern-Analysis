@echo off
REM Rainfall Analysis System - Quick Start Script
REM This script helps you run the GUI application

echo ========================================
echo   Rainfall Pattern Analysis System
echo   for India (IMERG GPM Data)
echo ========================================
echo.

REM Check if virtual environment exists
if exist ".venv\Scripts\python.exe" (
    echo Found virtual environment
    set "PYTHON_CMD=.venv\Scripts\python.exe"
    set "PIP_CMD=.venv\Scripts\pip.exe"
) else (
    echo Virtual environment not found, using system Python
    set "PYTHON_CMD=python"
    set "PIP_CMD=pip"
    
    REM Check if Python is installed
    python --version >nul 2>&1
    if errorlevel 1 (
        echo ERROR: Python is not installed or not in PATH
        echo Please install Python 3.7 or higher from https://www.python.org/
        pause
        exit /b 1
    )
)

echo Using: %PYTHON_CMD%
%PYTHON_CMD% --version
echo.

REM Check if required packages are installed
echo Checking for required packages...
%PYTHON_CMD% -c "import numpy, pandas, netCDF4, matplotlib" 2>nul
if errorlevel 1 (
    echo.
    echo Some required packages are missing.
    echo Installing dependencies automatically...
    echo.
    %PIP_CMD% install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo ERROR: Failed to install dependencies
        pause
        exit /b 1
    )
    echo.
    echo Dependencies installed successfully!
    echo.
)

echo.
echo Launching GUI application...
echo.
%PYTHON_CMD% gui.py

if errorlevel 1 (
    echo.
    echo ERROR: Failed to launch application
    pause
)
