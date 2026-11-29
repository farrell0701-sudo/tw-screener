# L-162：L-113 D2 下市 B 必報檢查重做——暫補 3069 下市日（lab/data/delist_overrides.json）。資料修正，不計試驗。
# 執行：PYTHONPATH=lab/tools/pqshim python lab/core/run.py L-162
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'kit')); sys.path.insert(0, str(LAB / 'core'))
from data import Base
import engine, rank, evalu as E

NP = 100; SEG = ('2005–15', '2016–20', '2021–26', '2016–26')
LOG = []
def log(s): LOG.append(s); print(s, flush=True)


def run(B, delist):
    SX, SV = engine.load_spec('x1'), engine.load_spec('v41')
    sims = [rank.RankSim(dict(S, delist=delist), B) for S in (SX, SV)]
    outs = [s.run(NP) for s in sims]
    paths = [rank.mix_series([outs[0]['paths'][i], outs[1]['paths'][i]], [0.6, 0.4]) for i in range(NP)]
    return dict(sims=sims, outs=outs, paths=paths, t=E.seg_table(paths, {k: E.SEGS[k] for k in SEG + ('全期',)}))


def frozen(o, name):
    """B 下凍結過的部位（最後有效日跌停鎖死）：代碼、進場、結束、原因、路徑數。"""
    rows = [(x[0], x[1], x[2], x[6]) for i, tr in enumerate(o['trades']) for x in tr if x[8]]
    if not rows: return []
    d = pd.DataFrame(rows, columns=['代碼', '進場', '結束', '原因'])
    g = d.groupby(['代碼', '進場', '結束', '原因']).size().reset_index(name='路徑數')
    return [f"| {name} | {r.代碼} | {r.進場:%Y-%m-%d} | {r.結束:%Y-%m-%d} | {r.原因} | {r.路徑數} |" for r in g.itertuples()]


def main():
    B = Base()
    log('# L-162 下市 B 必報檢查重做（暫補 3069 下市日 2013-04-29）\n')
    res = {'A': run(B, {'mode': 'A'})}
    for disc in (0.0, 0.5, 1.0):
        res[f'B{disc:.0%}'] = run(B, {'mode': 'B', 'discount': disc, 'overrides': 'lab/data/delist_overrides.json'})
    res['B100%（不補，同 L-113 D2）'] = run(B, {'mode': 'B', 'discount': 1.0})
    log(f"暫補：{res['B0%']['sims'][1].overridden}\n")
    log('| 版本 | ' + ' | '.join(SEG) + ' | 全期回撤 |\n|---|---|---|---|---|---|')
    for k, r in res.items():
        t = r['t']; log(f'| {k} | ' + ' | '.join(f"{t.loc[s, 'Calmar']:.2f}" for s in SEG) + f" | {t.loc['全期', '回撤']:.1%} |")
    tA, tB = res['A']['t'], res['B100%']['t']
    diff = {s: tB.loc[s, 'Calmar'] - tA.loc[s, 'Calmar'] for s in SEG[:3]}; worst = max(abs(v) for v in diff.values())
    log('\n合併版 Calmar 差（B 100% − A）：' + '；'.join(f'{s} {v:+.2f}' for s, v in diff.items()))
    keepA = worst <= 0.1
    log(f"\n**判準（任一段差 > 0.1 → 回報）：最大差 {worst:.2f} → {'維持 A，撤銷 L-113 D2 的「需回報」' if keepA else '仍需回報使用者'}**\n")
    log('## 凍結部位（B 0%，暫補後）\n\n| 子策略 | 代碼 | 進場 | 結束 | 原因 | 路徑數 |\n|---|---|---|---|---|---|')
    for o, nm in zip(res['B0%']['outs'], ('X1', 'V4.1')): [log(x) for x in frozen(o, nm)]
    never = sum(1 for o in res['B0%']['outs'] for tr in o['trades'] for x in tr if x[8] and x[6] == '期末未平倉')
    log(f'\n仍無下市日、永不回收的凍結部位：{never} 筆（100 路徑合計）。')
    n = {k: (sum(len(t) for t in r['outs'][0]['trades']), sum(len(t) for t in r['outs'][1]['trades'])) for k, r in res.items()}
    log('\n交易筆數（X1、V4.1）：' + '；'.join(f'{k} {a:,}、{b:,}' for k, (a, b) in n.items()))
    head = f"B(100%)−A 最大差 {worst:.2f}（{'維持 A' if keepA else '需回報'}）"
    series = {f'merge_{k}': E.path_mean(r['paths']) for k, r in res.items() if k in ('A', 'B100%')}
    return dict(summary='\n'.join(LOG), headline=head, series=series, n_variants=0)
