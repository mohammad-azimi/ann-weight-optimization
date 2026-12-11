@echo off
rem Use the project folder even when this file starts from another drive.
cd /d "%~dp0"
rem Use the Python launcher when it is available and fall back to python.
where py >nul 2>nul
if errorlevel 1 (
    python -m venv .venv
) else (
    py -3 -m venv .venv
)
if errorlevel 1 goto failed
rem Install the project dependencies into its virtual environment.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
rem Verify the numerical routines before marking setup as successful.
".venv\Scripts\python.exe" verify.py
if errorlevel 1 goto failed
echo Setup completed. Run RUN_DEMO.cmd to open the results explorer.
pause
exit /b 0
rem Keep the console open so the setup error can be read.
:failed
echo Setup failed. Check the error shown above.
pause
exit /b 1
