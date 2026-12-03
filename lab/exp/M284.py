# M-284：L-174 各版本年化夏普、年化波動（路徑中位數）。描述性，不計 DSR。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank
import L171
from L165 import SEEDS, NP, END, SEGS, combine


def met(paths):
    out = {}
    for nm, (lo, hi) in SEGS.items():
        S, V, C = [], [], []
        for p in paths:
            r = p.loc[lo:hi].dropna(); sd = r.std()
            e = (1 + r).cumprod(); cg = e.iloc[-1] ** (252 / len(r)) - 1; md = (e / e.cummax() - 1).min()
            S.append(r.mean() / sd * np.sqrt(252)); V.append(sd * np.sqrt(252)); C.append(cg)
        out[nm] = (np.median(S), np.median(V), np.median(C), np.array(S))
    return out


def main():
    B = Base(); S = L171.XFix(B)
    XP = [S.path(p, ('all', 10, 1.0), 'E1', sb)[0] for sb in SEEDS for p in range(NP)]
    VP, X1P, BM = [], [], []
    rv = rank.RankSim(engine.load_spec('v41'), B); r1 = rank.RankSim(engine.load_spec('x1'), B)
    mix = rank.MixSim(engine.load_spec('small_combo'), B)
    for sb in SEEDS:
        VP += [p.loc[:END] for p in rv.run(NP, seed_base=sb, end=S.TEND)['paths']]
        X1P += [p.loc[:END] for p in r1.run(NP, seed_base=sb, end=S.TEND)['paths']]
        BM += [p.loc[:END] for p in mix.run(NP, seed_base=sb, end=S.TEND)['paths']]
    A = {'X 單獨（E1）': XP, 'V4.1 單獨': VP, 'X1 單獨': X1P, '新基準（X1 60%＋V4.1 40%）': BM,
         'X 60%＋V4.1 40%（L-174 主）': [rank.mix_series([a, b], [0.6, 0.4]) for a, b in zip(XP, VP)],
         'X 50%＋V4.1 50%': [rank.mix_series([a, b], [0.5, 0.5]) for a, b in zip(XP, VP)],
         '等風險': [combine(a, b, 'er')[0] for a, b in zip(XP, VP)]}
    M = {k: met(v) for k, v in A.items()}
    L = ['# M-284：L-174 各版本年化夏普（3 組種子 × 100 路徑中位數；到 2024-12-31；不扣無風險利率）\n']
    L.append('| 版本 | ' + ' | '.join(SEGS) + ' |'); L.append('|' + '---|' * (len(SEGS) + 1))
    for k, m in M.items(): L.append(f'| {k} | ' + ' | '.join(f"{m[s][0]:.2f}（年化 {m[s][2]:+.1%}，波動 {m[s][1]:.1%}）" for s in SEGS) + ' |')
    L.append('\n## 主版本夏普差（逐路徑配對中位數）與三組種子方向\n'); L.append('| 對照 | ' + ' | '.join(SEGS) + ' |'); L.append('|' + '---|' * (len(SEGS) + 1))
    mm = M['X 60%＋V4.1 40%（L-174 主）']
    for ref in ('X 單獨（E1）', '新基準（X1 60%＋V4.1 40%）'):
        cells = []
        for s in SEGS:
            d = mm[s][3] - M[ref][s][3]; sd = ''.join('+' if np.median(d[i * NP:(i + 1) * NP]) > 0 else '−' for i in range(len(SEEDS)))
            cells.append(f'{np.median(d):+.2f}（{sd}）')
        L.append(f'| 相對 {ref} | ' + ' | '.join(cells) + ' |')
    s16 = '2016–24' if '2016–24' in SEGS else list(SEGS)[-1]
    head = f"夏普 2016–24：主版本 {mm[s16][0]:.2f}、X {M['X 單獨（E1）'][s16][0]:.2f}、新基準 {M['新基準（X1 60%＋V4.1 40%）'][s16][0]:.2f}"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head)


if __name__ == '__main__':
    print(main()['summary'])
