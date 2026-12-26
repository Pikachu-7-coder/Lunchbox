@echo off
cd /d "%~dp0"
where pythonw >nul 2>nul
if %errorlevel%==0 (
  start "" pythonw lunchbox\desktop_app.py
) else (
  start "" python lunchbox\desktop_app.py
)
