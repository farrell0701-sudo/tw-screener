@echo off
REM 模擬交易每日執行（Windows）。用法：lab\kit\daily.bat <帳本資料夾> [第一次才需要：開始日期 YYYY-MM-DD]
REM 先在 tw-data 那邊完成當天的資料更新，再跑這支。
cd /d "%~dp0\..\.."
if "%~1"=="" (echo 請給帳本資料夾，例如 C:\tw-sim\slow_info & exit /b 1)
set LAB_CACHE=lab\cache\live
if "%TWDATA%"=="" set TWDATA=..\tw-data
set TWDATA_LIVE=1
python lab\data\panel.py || exit /b 1
python lab\core\feat.py AF || exit /b 1
if "%~2"=="" (python lab\kit\live.py --book "%~1") else (python lab\kit\live.py --book "%~1" --start "%~2")
