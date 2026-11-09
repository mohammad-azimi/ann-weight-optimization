@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    python -m venv .venv
) else (
    py -3 -m venv .venv
)
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" verify.py
if errorlevel 1 goto failed
echo Setup completed. Run RUN_DEMO.cmd to open the results explorer.
pause
exit /b 0
:failed
echo Setup failed. Check the error shown above.
pause
exit /b 1
