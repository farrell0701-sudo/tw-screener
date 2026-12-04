# M-297：兩個價格條件扣成本後的貢獻（四格拆解：P、P∩W、P∩D、P∩W∩D）。描述性，L-186 期間不改規則。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full

SEEDS = (1000, 2000, 3000); NP = 100; END = '2026-11-13'
SEGS = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24': ('2021-01-01', '2024-12-31'), '2025–26.11': ('2025-01-01', END)}
W = {'kind': 'lt', 'factor': 'WR50', 'value': 20}; D = {'kind': 'ge', 'factor': 'DHC250', 'value': -0.05}
VARS = {'P 營收池': [], 'P∩W（X 原版）': [W], 'P∩D': [D], 'P∩W∩D（主候選）': [W, D]}


def met(r):
    r = r.dropna(); e = (1 + r).cumprod(); cg = e.iloc[-1] ** (252 / len(r)) - 1; md = (e / e.cummax() - 1).min(); return cg, md, cg / -md


def main():
    B = Base(); S0 = engine.load_spec('x_dh5'); out = {}; seedc = {}
    for nm, flt in VARS.items():
        sim = full.FullSim(dict(S0, filters=flt), B); M = {s: [] for s in SEGS}; sc = {s: [] for s in SEGS}
        for sb in SEEDS:
            tmp = {s: [] for s in SEGS}
            for p in range(NP):
                r, A = sim.path(p, sb, start='2005-01-01', end=END)
                for s, (lo, hi) in SEGS.items(): tmp[s].append(met(r.loc[lo:hi]))
            for s in SEGS: M[s] += tmp[s]; sc[s].append(np.median([x[2] for x in tmp[s]]))
        out[nm] = {s: np.median(np.array(M[s]), 0) for s in SEGS}; seedc[nm] = sc
        # 平均現金與持股（確定路徑）
        A = full.Account(sim, 1.0, 0.0, np.random.default_rng(0)); d = sim.dates; i0 = int(d.searchsorted(pd.Timestamp('2005-01-01'))); T = int(d.searchsorted(pd.Timestamp(END), side='right'))
        cash = []; nh = []
        for i in range(i0, T): A.step(i, i0); cash.append(A.cash / A.eqp if A.eqp > 0 else 1); nh.append((A.sh > 0).sum())
        out[nm]['現金'] = pd.Series(cash, index=d[i0:T]); out[nm]['檔數'] = pd.Series(nh, index=d[i0:T])
    main_ = 'P∩W∩D（主候選）'
    L = ['# M-297：價格條件扣成本後的貢獻（四格拆解）\n', '3 組種子 × 100 路徑中位數；E1b、滑價 0.30%。格式：年化／最大回撤／Calmar。\n',
         '| 組合 | ' + ' | '.join(SEGS) + ' | 平均現金（各段） | 平均持股（各段） |', '|' + '---|' * (len(SEGS) + 3)]
    for nm in VARS:
        o = out[nm]
        cs = '／'.join(f"{o['現金'].loc[lo:hi].mean():.0%}" for lo, hi in SEGS.values()); hs = '／'.join(f"{o['檔數'].loc[lo:hi].mean():.1f}" for lo, hi in SEGS.values())
        L.append(f'| {nm} | ' + ' | '.join(f"{o[s][0]:+.1%}／{o[s][1]:.1%}／{o[s][2]:.2f}" for s in SEGS) + f' | {cs} | {hs} |')
    L.append('\n## 相對主候選的 Calmar 差（3 組種子各自中位數，方向是否一致）\n| 組合 | ' + ' | '.join(SEGS) + ' |\n|' + '---|' * (len(SEGS) + 1))
    simp = []
    for nm in VARS:
        if nm == main_: continue
        cells = []; ok = True
        for s in SEGS:
            dd = out[nm][s][2] - out[main_][s][2]; per = [a - b for a, b in zip(seedc[nm][s], seedc[main_][s])]
            same = all(x > 0 for x in per) or all(x < 0 for x in per); cells.append(f"{dd:+.2f}（{'一致' if same else '不一致'}）")
            if s != '2005–15' and dd < -0.15: ok = False
        if ok: simp.append(nm)
        L.append(f'| {nm} | ' + ' | '.join(cells) + ' |')
    head = ('可簡化候選：' + '、'.join(simp) + '（僅候選，L-186 後另登記）') if simp else '沒有可簡化候選：拿掉任一價格條件都有段落 Calmar 低於主候選 0.15 以上'
    L.insert(1, f'**結論（事前規則）：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
