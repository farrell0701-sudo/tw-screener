#!/usr/bin/env bash
# 新對話開工：在雲端沙箱準備回測環境（全新約 12 分鐘；已建好的步驟自動跳過）
# 用法（在 tw-screener 根目錄）：bash lab/tools/setup_sandbox.sh          準備＋驗收（重現 L-163，約 3 分鐘）
#                               bash lab/tools/setup_sandbox.sh --quick  只準備，不驗收
# 每步只印一行；詳細輸出在 lab/cache/setup.log（已列入 .gitignore，不會提交）。
# 使用者自己的 Windows 電腦不需要這個腳本（資料與快取已在本機）。
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd); mkdir -p lab/cache; LOG=lab/cache/setup.log; : > "$LOG"
step() { echo "▶ $1"; }
fail() { echo "✗ $1（詳見 $LOG 最後幾行）"; exit 1; }

# 0. 標籤與資料路徑一律讀 lab/config.toml，不寫死
read -r TAG TWREL < <(python -c "import tomllib;c=tomllib.load(open('lab/config.toml','rb'))['data'];print(c['tag'],c['twdata'])")
TW=$(cd "$ROOT" && python -c "import os;print(os.path.abspath('$TWREL'))")

# 1. 研究分支最新
git pull -q origin research/lab >>"$LOG" 2>&1 || fail "git pull 失敗"
step "research/lab 已最新：$(git log -1 --format='%h %s')"

# 2. tw-data 固定標籤（私人 repo；工作階段要先加入 farrell0701-sudo/tw-data 的讀取權限）
if [ -d "$TW/.git" ] && [ "$(git -C "$TW" describe --tags --exact-match 2>/dev/null)" = "$TAG" ]; then
  step "tw-data $TAG 已存在，跳過下載"
else
  [ -e "$TW" ] && fail "$TW 已存在但不是乾淨的 $TAG，請人工確認，不自動刪除"
  step "下載 tw-data $TAG（約 4 GB、2～3 分鐘）"
  git clone -q --depth 1 --branch "$TAG" https://github.com/farrell0701-sudo/tw-data "$TW" >>"$LOG" 2>&1 \
    || fail "tw-data 下載失敗（是否已在工作階段加入 tw-data 權限？）"
fi

# 3. pyarrow（裝不起來就改用 pqshim）
export PYTHONPATH="${PYTHONPATH:-}"
if ! python -c "import pyarrow" 2>/dev/null; then
  pip install -q --break-system-packages pyarrow >>"$LOG" 2>&1 || true
fi
if python -c "import pyarrow" 2>/dev/null; then step "pyarrow 可用"
else export PYTHONPATH="$ROOT/lab/tools/pqshim${PYTHONPATH:+:$PYTHONPATH}"; step "pyarrow 裝不起來，改用 pqshim"; fi

# 4. 面板 → 特徵 → 訊號（已建且比面板新就跳過）
newer() { [ -d "$1" ] && [ -n "$(ls "$1"/*.npy 2>/dev/null)" ] && \
  python -c "import sys,glob,os;p=os.path.getmtime('lab/cache/panel/info.json');sys.exit(0 if min(os.path.getmtime(f) for f in glob.glob('$1/*.npy'))>=p else 1)"; }
PTAG=$(python -c "import json;print(json.load(open('lab/cache/panel/info.json',encoding='utf-8')).get('tag',''))" 2>/dev/null || true)
if [ "$PTAG" = "$TAG" ]; then step "面板 $TAG 已建，跳過"
else
  step "建面板（約 15 秒）"
  python lab/data/panel.py >>"$LOG" 2>&1 || fail "建面板失敗"
  git checkout -q -- lab/data/PANEL_REPORT.md 2>/dev/null || true   # 報告只差時間戳，不留變更
fi
if newer lab/cache/feat/AF; then step "特徵快取已建，跳過"
else step "建特徵快取 feat AF（約 6 分鐘）"; python lab/core/feat.py AF >>"$LOG" 2>&1 || fail "feat AF 失敗"; fi
if newer lab/cache/sig/fix; then step "訊號快取已建，跳過"
else step "建訊號快取 signals fix（約 15 秒）"; python lab/core/signals.py fix >>"$LOG" 2>&1 || fail "signals fix 失敗"; fi

# 5. 驗收：逐筆重現定版基準 L-163
if [ "${1:-}" = "--quick" ]; then step "略過驗收（--quick）"
else
  step "驗收：重現 L-163（約 3 分鐘）"
  python lab/kit/test_kit_l113.py >>"$LOG" 2>&1 || fail "驗收未通過"
  grep -q "驗收：通過" "$LOG" || fail "驗收未通過"
fi

echo "═══ 環境就緒：tw-data $TAG｜$(python lab/tools/status.py 2>/dev/null | grep '開工檢核')"
