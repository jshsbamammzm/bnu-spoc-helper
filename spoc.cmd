@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "VENV_PY=%SCRIPT_DIR%.venv\Scripts\python.exe"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

if not exist "%VENV_PY%" (
    echo [ERROR] Project virtual environment not found: "%VENV_PY%"
    echo Please initialize it first:
    echo   python -m venv .venv
    echo   .\.venv\Scripts\pip install -r requirements.txt
    exit /b 1
)

"%VENV_PY%" "%SCRIPT_DIR%main.py" %*
exit /b %ERRORLEVEL%
