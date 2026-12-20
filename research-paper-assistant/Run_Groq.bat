@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto deps
where py >nul 2>nul
if errorlevel 1 goto fallback
py -3.12 -m venv .venv 2>nul
if errorlevel 1 py -3.11 -m venv .venv 2>nul
if exist ".venv\Scripts\python.exe" goto deps
:fallback
python -m venv .venv
if errorlevel 1 goto fail
:deps
if exist ".venv\ready" goto start
echo Installing dependencies. First run can take several minutes.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo ready>".venv\ready"
:start
".venv\Scripts\python.exe" launch.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check the message above. Use Python 3.11 or 3.12 and an internet connection.
pause
exit /b 1
