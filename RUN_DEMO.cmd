@echo off
rem Run the demo from the project folder so relative paths resolve.
cd /d "%~dp0"
rem Check that setup created the virtual environment before launching.
if not exist ".venv\Scripts\python.exe" (
    echo Run SETUP.cmd first.
    pause
    exit /b 1
)
rem Open the explorer with the bundled reference results.
".venv\Scripts\python.exe" demo.py
rem Leave the error visible if the demo fails to start.
if errorlevel 1 pause
