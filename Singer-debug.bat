@echo off
rem Same, but keeps the console so tracebacks and log lines stay visible.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m singer
echo.
echo --- Singer exited. Press any key to close. ---
pause >nul
