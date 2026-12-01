@echo off
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
    echo Please create the environment using README.md first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m shadow_pong.motion train --kind mlp --output runs/mlp.pt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m shadow_pong.motion train --kind gru --output runs/gru.pt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m shadow_pong.motion train --kind gru --combined --output runs/gru-combined.pt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m shadow_pong.motion evaluate --checkpoints runs/mlp.pt runs/gru.pt runs/gru-combined.pt
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Training or evaluation failed. See the error above.
pause
exit /b 1
