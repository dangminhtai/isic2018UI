@echo off
setlocal
cd /d "%~dp0"
set "APP_PYTHON=%LOCALAPPDATA%\ISIC_Deploy\.venv\Scripts\python.exe"
if not exist "%APP_PYTHON%" (
    echo Python environment not found. See README.md for installation.
    pause
    exit /b 1
)
echo Starting ISIC Deploy. Keep this window open while using the app.
echo Open the local URL printed below in your browser.
"%APP_PYTHON%" -u app.py
if errorlevel 1 (
    echo.
    echo The app could not start. See the error above.
    pause
    exit /b 1
)
