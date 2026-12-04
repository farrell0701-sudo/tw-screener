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
if "%SPEC%"=="" set SPEC=slow_info
if "%CAPITAL%"=="" set CAPITAL=1000000
REM CAPITAL：第一次建帳本時的模擬資金（之後以帳本記錄為準）
REM 策略設定檔：slow_info（預設）、x、x_dh5
if "%~2"=="" (python lab\kit\live.py --book "%~1" --spec %SPEC%) else (python lab\kit\live.py --book "%~1" --spec %SPEC% --start "%~2" --capital %CAPITAL%)
