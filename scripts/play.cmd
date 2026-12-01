@echo off
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
    echo Please follow README.md to create the environment first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m shadow_pong.game %*
if errorlevel 1 pause
