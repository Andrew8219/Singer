@echo off
rem Launch Singer with a double click. No console window.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m singer
