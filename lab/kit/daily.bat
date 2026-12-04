@echo off
REM Daily run. Usage: lab\kit\daily.bat BOOK_FOLDER [START_DATE first time only]
REM Env: SPEC (slow_info / x / x_dh5), CAPITAL (first run only), TWDATA
set "KIT=%~dp0"
cd /d "%KIT%..\.."
if "%~1"=="" (echo Usage: lab\kit\daily.bat C:\tw-sim\slow_info & exit /b 1)
set LAB_CACHE=lab\cache\live
if "%TWDATA%"=="" set TWDATA=..\tw-data
set TWDATA_LIVE=1
python lab\data\panel.py || exit /b 1
python lab\core\feat.py AF || exit /b 1
if "%SPEC%"=="" set SPEC=slow_info
if "%CAPITAL%"=="" set CAPITAL=1000000
if "%~2"=="" (python lab\kit\live.py --book "%~1" --spec %SPEC%) else (python lab\kit\live.py --book "%~1" --spec %SPEC% --start "%~2" --capital %CAPITAL%)
