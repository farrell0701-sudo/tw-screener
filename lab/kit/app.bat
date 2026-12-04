@echo off
REM tw-sim paper trading app. Double-click in File Explorer. Keep this window open.
set "KIT=%~dp0"
cd /d "%KIT%..\.."
python "%KIT%app.py"
pause
