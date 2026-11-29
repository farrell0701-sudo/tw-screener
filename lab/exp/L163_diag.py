# L-163 判準 2「查來源」：v1.1 → v1.1.1 的新基準差異分解（資料修正診斷，不計試驗）。
#   (a) v1.1.1＋v1.1 的產業標籤（只換 meta.industry）→ 分出「產業標籤更新」與「其他資料修正（6130 合併、5271／6536 減資事件）」。
#   (b) 5271、6536 在 v1.1／v1.1.1 是否被持有過（v1.1 的假跳空期間）。
# 執行：PYTHONPATH=lab/tools/pqshim python lab/exp/L163_diag.py  → lab/results/L163/diag.md
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'kit')); sys.path.insert(0, str(LAB / 'core'))
from data import Base
import engine, rank, evalu as E

NP = 100; SEG = ('2005–15', '2016–20', '2021–26')
LOG = []
def log(s=''): LOG.append(s); print(s, flush=True)


def run(B, force=False):
    outs = [rank.RankSim(engine.load_spec(n), B, force_signals=force).run(NP) for n in ('x1', 'v41')]
    paths = [rank.mix_series([outs[0]['paths'][i], outs[1]['paths'][i]], [0.6, 0.4]) for i in range(NP)]
    segs = {k: E.SEGS[k] for k in SEG}
    return dict(outs=outs, t=E.seg_table(paths, segs), tx=E.seg_table(outs[0]['paths'], segs), tv=E.seg_table(outs[1]['paths'], segs))


def row(nm, r):
    return f'| {nm} | ' + ' | '.join(f"{r[k].loc[s, 'Calmar']:.2f}" for k in ('t', 'tx', 'tv') for s in SEG) + ' |'


B = Base()
if sys.argv[1:] != ['old']: log('# L-163 判準 2 診斷：v1.1 → v1.1.1 差異來源\n')
if sys.argv[1:] != ['old']: log('| 版本 | 合併 05–15 | 合併 16–20 | 合併 21–26 | X1 05–15 | X1 16–20 | X1 21–26 | V4.1 05–15 | V4.1 16–20 | V4.1 21–26 |\n|' + '---|' * 10)
if sys.argv[1:] == ['old']:                  # 子程序：LAB_CACHE 指向 v1.1 面板
    r = run(B); r['outs'] = [dict(trades=o['trades']) for o in r['outs']]
    pickle.dump(r, open(LAB / 'cache' / 'L163_old.pkl', 'wb')); sys.exit()
import subprocess, os
subprocess.run([sys.executable, __file__, 'old'], check=True, env=dict(os.environ, LAB_CACHE=str(LAB / 'cache' / 'v11')))
old = pickle.load(open(LAB / 'cache' / 'L163_old.pkl', 'rb'))
full = run(B)
log(row('v1.1（L-113）', old))
# (a) v1.1.1＋v1.1 產業標籤
mo = pd.read_parquet(LAB / 'cache' / 'panel_v11' / 'meta.parquet').set_index('security_key')['industry']
M = B.P['meta']; keep = M['industry'].copy()
M['industry'] = [mo.get(k, v) for k, v in zip(M['security_key'], M['industry'])]
nchg = int((M['industry'].fillna('') != keep.fillna('')).sum())
mid = run(B, force=True)
log(row(f'v1.1.1＋v1.1 產業標籤（換回 {nchg} 檔）', mid))
log(row('v1.1.1（L-163 A）', full))
d = {k: [(mid[k].loc[s, 'Calmar'] - old[k].loc[s, 'Calmar'], full[k].loc[s, 'Calmar'] - mid[k].loc[s, 'Calmar']) for s in SEG] for k in ('t', 'tx', 'tv')}
log('\n合併版 Calmar 差分解（其他資料修正／產業標籤更新）：' + '；'.join(f'{s} {a:+.2f}／{b:+.2f}' for s, (a, b) in zip(SEG, d['t'])))
# (b) 5271、6536 持有紀錄
log('\n## 5271、6536（v1.1 減資停牌假跳空 +50.8%、+108.3%）持有紀錄\n')
for nm, r in (('v1.1', old), ('v1.1.1', full)):
    for sub, o in zip(('X1', 'V4.1'), r['outs']):
        h = [(x[0], x[1], x[2], x[4]) for tr in o['trades'] for x in tr if x[0] in ('5271', '6536') and x[2] >= pd.Timestamp('2026-08-01')]
        log(f"- {nm} {sub}：{len(h)} 筆" + (f"（平均報酬 {np.mean([x[3] for x in h]):+.1%}，例 {h[0][0]} {h[0][1]:%Y-%m-%d}→{h[0][2]:%Y-%m-%d}）" if h else ''))
(LAB / 'results' / 'L163' / 'diag.md').write_text('\n'.join(LOG) + '\n', encoding='utf-8')
