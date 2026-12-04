# 開工檢核：每個新對話的第一個動作。
# 用法：python lab/tools/status.py
#   1. 檢查本機是否落後遠端 research/lab（落後就停下，先 git pull）。
#   2. 啟用提交前檢查（core.hooksPath＝lab/tools/hooks，擋資料檔）。
#   3. 列出：最新提交、下一個編號（主線、書線）、資料標籤、累計試驗次數、未提交變更。
#   第一則回覆要把這些數字報告給使用者（不可憑記憶）。
import re, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; LAB = ROOT / 'lab'
def git(*a): return subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, encoding='utf-8', errors='replace').stdout.strip()

try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass
ok = True
git('fetch', '-q', 'origin', 'research/lab')
behind = git('rev-list', '--count', 'HEAD..origin/research/lab')
if behind and behind != '0':
    print(f'✗ 本機落後遠端 {behind} 個提交：先執行 git pull origin research/lab，再重跑本檢查。'); ok = False
git('config', 'core.hooksPath', 'lab/tools/hooks')
print('✓ 提交前檢查已啟用（擋資料檔、> 5MB 檔）' if git('config', 'core.hooksPath') == 'lab/tools/hooks' else '✗ 提交前檢查未啟用')

def nums(prefix):
    s = set()
    for f in ('registry_L.md', 'registry_M.md'):
        for m in re.finditer(rf'^##\s+{prefix}-(\d+)', (LAB / 'registry' / f).read_text(encoding='utf-8'), re.M): s.add(int(m.group(1)))
    return s
M, L = nums('M'), nums('L')
nxt = lambda s, lo, hi: max([x for x in s if lo <= x <= hi], default=lo - 1) + 1
print(f"最新提交：{git('log', '-1', '--format=%h %ad %s', '--date=format:%Y-%m-%d %H:%M')}")
def nxt_main(s, book_lo, book_hi):      # 主線跳過書線保留範圍（M-300～399、L-200～299），用完 1～保留下限後從保留上限＋1 接續
    v = max([x for x in s if x < book_lo or x > book_hi], default=0) + 1
    return book_hi + 1 if book_lo <= v <= book_hi else v
print(f"下一個編號（主線）：M-{nxt_main(M, 300, 399)}、L-{nxt_main(L, 200, 299)}")
print(f"下一個編號（書線，lab/book/README.md）：M-{nxt(M, 300, 399)}、L-{nxt(L, 200, 299)}")
tag = re.search(r'tw-data 標籤 `([^`]+)`', (ROOT / 'CLAUDE.md').read_text(encoding='utf-8'))
try: info = json.loads((LAB / 'cache' / 'panel' / 'info.json').read_text(encoding='utf-8'))
except Exception: info = {}
print(f"資料標籤（CLAUDE.md）：{tag.group(1) if tag else '?'}｜本機面板：{info.get('tag', '尚未建置')}（建於 {info.get('built', '?')}）")
if tag and info.get('tag') and info['tag'] != tag.group(1): print('✗ 本機面板標籤與 CLAUDE.md 不一致，先重建面板。'); ok = False
# 衍生快取比面板舊 → 欄位可能錯位（2026-11-29：M244 籌碼快取仍是 v1.1 的 3,036 檔，面板已是 3,035 檔，test_kit 因此不通過）
C = ROOT / 'lab' / 'cache'; pinfo = C / 'panel' / 'info.json'
if pinfo.exists():
    pt = pinfo.stat().st_mtime
    REB = {'feat/AF': 'python lab/core/feat.py AF', 'feat/AF_C': 'python lab/core/feat.py AF_C',
           'sig/fix': 'python lab/core/signals.py fix', 'sig/compat': 'python lab/core/signals.py compat',
           'M244': 'python lab/exp/M244_prep.py'}
    for k, cmd in REB.items():
        d = C / k
        fs = [f for f in d.glob('*.npy')] if d.is_dir() else []
        if fs and min(f.stat().st_mtime for f in fs) < pt:
            print(f'✗ 快取 lab/cache/{k} 比面板舊（面板重建後未更新）：執行 PYTHONPATH=lab/tools/pqshim {cmd}'); ok = False
t = json.loads((LAB / 'registry' / 'trials.json').read_text(encoding='utf-8'))
print(f"累計試驗（DSR）：{t['N0'] + sum(x['variants'] for x in t['log'])}；最後執行：{t['log'][-1]['id']}（{t['log'][-1]['date']}）")
d = git('status', '--porcelain')
print('未提交變更：' + ('無' if not d else '\n' + d))
print('\n開工檢核：' + ('通過' if ok else '未通過，先處理 ✗ 項目'))
