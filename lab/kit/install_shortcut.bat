@echo off
REM Create desktop + Start menu shortcut for the paper trading app (run once).
chcp 65001 >nul
python "%~dp0make_shortcut.py"
pause
