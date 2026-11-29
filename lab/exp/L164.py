# L-164：V4.1 拿掉產業過濾（L-106 拿掉條件；非盲；3 組種子 × 100 路徑）。計 1 個變體。
# 執行：PYTHONPATH=lab/tools/pqshim python lab/core/run.py L-164
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'kit')); sys.path.insert(0, str(LAB / 'core'))
from data import Base
import engine, rank, evalu as E

SEEDS = (1000, 2000, 3000); NP = 100; SEG = ('2005–15', '2016–20', '2021–26'); TH = -0.15


def held(trades, dates):
    """交易紀錄 → {(代碼, 日)} 持有集合（進場日～出場前一日）。"""
    s = set(); di = {d: i for i, d in enumerate(dates)}
    for x in trades:
        a, b = di.get(x[1]), di.get(x[2])
        if a is None or b is None: continue
        for t in range(a, b): s.add((x[0], t))
    return s


def run(B, noind):
    SX, SV = engine.load_spec('x1'), engine.load_spec('v41')
    if noind: SV = dict(SV, signals=dict(SV['signals'], rules={**SV['signals']['rules'], 'v_ind': False}))
    sx, sv = rank.RankSim(SX, B), rank.RankSim(SV, B)
    out = dict(m=[], x=[], v=[], tx=[], tv=[])
    for sb in SEEDS:
        ox, ov = sx.run(NP, seed_base=sb), sv.run(NP, seed_base=sb)
        out['x'] += ox['paths']; out['v'] += ov['paths']; out['tx'] += ox['trades']; out['tv'] += ov['trades']
        out['m'] += [rank.mix_series([ox['paths'][i], ov['paths'][i]], [0.6, 0.4]) for i in range(NP)]
    return out


def main():
    B = Base(); segs = {k: E.SEGS[k] for k in SEG}
    R = {'定版（有產業過濾）': run(B, False), '拿掉產業過濾': run(B, True)}
    a, b = list(R)
    T = {k: {s: E.seg_table(r[s][:], segs) for s in ('m', 'x', 'v')} for k, r in R.items()}
    L = ['# L-164 V4.1 拿掉產業過濾（3 組種子 × 100 路徑，中位數）\n',
         '| 版本 | 合併 ' + ' | 合併 '.join(SEG) + ' | V4.1 ' + ' | V4.1 '.join(SEG) + ' | 合併回撤 2005–15 |', '|' + '---|' * 8]
    for k in R:
        t = T[k]; L.append(f'| {k} | ' + ' | '.join(f"{t['m'].loc[s, 'Calmar']:.2f}" for s in SEG) + ' | ' + ' | '.join(f"{t['v'].loc[s, 'Calmar']:.2f}" for s in SEG) + f" | {t['m'].loc['2005–15', '回撤']:.1%} |")
    d = {s: T[b]['m'].loc[s, 'Calmar'] - T[a]['m'].loc[s, 'Calmar'] for s in SEG}
    dv = {s: T[b]['v'].loc[s, 'Calmar'] - T[a]['v'].loc[s, 'Calmar'] for s in SEG}
    L.append('\n合併版差距（拿掉 − 定版）：' + '；'.join(f'{s} {v:+.2f}' for s, v in d.items()))
    L.append('V4.1 單獨差距：' + '；'.join(f'{s} {v:+.2f}' for s, v in dv.items()))
    # 各組種子
    L.append('\n各組種子的合併版差距：')
    for i, sb in enumerate(SEEDS):
        sl = slice(i * NP, (i + 1) * NP)
        ta, tb = E.seg_table(R[a]['m'][sl], segs), E.seg_table(R[b]['m'][sl], segs)
        L.append(f'- 種子 {sb}：' + '；'.join(f"{s} {tb.loc[s, 'Calmar'] - ta.loc[s, 'Calmar']:+.2f}" for s in SEG))
    P = E.boot_p(E.path_mean(R[b]['m']), E.path_mean(R[a]['m']))
    L.append(f'\n2016–26 配對區塊 bootstrap P（拿掉 > 定版，300 路徑平均）：{P:.2f}')
    remove = all(v >= TH for v in d.values())
    L.append(f"\n**判準（合併版三段差距都 ≥ {TH}）：{'拿掉（須獨立複核後才進定版）' if remove else '保留，產業過濾標記為「無法驗證（非時點標籤）」'}**")
    # 診斷
    L.append('\n## 診斷：為什麼 V4.1 單獨與合併版變化不一致\n\n| 版本 | X1–V4.1 日報酬相關 | V4.1 持股與 X1 重疊天數比例 | V4.1 交易筆數（300 路徑） | V4.1 每筆平均報酬 |\n|---|---|---|---|---|')
    for k, r in R.items():
        cx = E.path_mean(r['x']); cv = E.path_mean(r['v']); c = cx.align(cv, join='inner')
        cor = np.corrcoef(c[0].values, c[1].values)[0, 1]
        ov = []
        for i in range(0, len(r['tx']), 10):   # 每 10 條路徑取 1 條（共 30 條）
            hx, hv = held(r['tx'][i], B.dates), held(r['tv'][i], B.dates)
            ov.append(len(hx & hv) / max(len(hv), 1))
        nt = sum(len(t) for t in r['tv']); mr = np.mean([x[4] for t in r['tv'] for x in t])
        L.append(f'| {k} | {cor:.3f} | {np.mean(ov):.1%} | {nt:,} | {mr:+.2%} |')
    # 分段相關
    L.append('\n分段 X1–V4.1 日報酬相關（路徑平均）：')
    for k, r in R.items():
        cx = E.path_mean(r['x']); cv = E.path_mean(r['v'])
        L.append(f'- {k}：' + '；'.join(f"{s} {np.corrcoef(*[z.loc[lo:hi].values for z in cx.align(cv, join='inner')])[0, 1]:.3f}" for s, (lo, hi) in segs.items()))
    head = ('拿掉' if remove else '保留') + '；合併差距 ' + '/'.join(f'{v:+.2f}' for v in d.values()) + f'；V4.1 單獨 ' + '/'.join(f'{v:+.2f}' for v in dv.values())
    series = {'merge_base': E.path_mean(R[a]['m']), 'merge_noind': E.path_mean(R[b]['m'])}
    return dict(summary='\n'.join(L), headline=head, series=series, n_variants=1)
