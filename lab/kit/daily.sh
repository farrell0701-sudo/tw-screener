#!/usr/bin/env bash
# 模擬交易每日執行（Mac／Linux）。用法：bash lab/kit/daily.sh <帳本資料夾> [第一次才需要：開始日期 YYYY-MM-DD]
# 先在 tw-data 那邊完成當天的資料更新，再跑這支。
set -e
cd "$(dirname "$0")/../.."
BOOK="${1:?請給帳本資料夾，例如 ~/tw-sim/slow_info}"
export LAB_CACHE="lab/cache/live"           # 實盤快取，和研究用的分開
export TWDATA="${TWDATA:-../tw-data}"       # 每日更新的 tw-data（主分支）資料夾
export TWDATA_LIVE=1
python lab/data/panel.py
python lab/core/feat.py AF
SPEC="${SPEC:-slow_info}"
CAPITAL="${CAPITAL:-1000000}"               # 第一次建帳本時的模擬資金（之後以帳本記錄為準）
# SPEC：策略設定檔 slow_info（預設）、x、x_dh5
if [ -n "$2" ]; then python lab/kit/live.py --book "$BOOK" --spec "$SPEC" --start "$2" --capital "$CAPITAL"; else python lab/kit/live.py --book "$BOOK" --spec "$SPEC"; fi
