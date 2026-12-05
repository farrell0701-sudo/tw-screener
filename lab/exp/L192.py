# L-192：L-191 K＝10 的保留集一致性、滑價壓力、容量。判準見 registry_L.md L-192。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from L165 import SEEDS, NP, END
from L191 import CapSim

HO = ('2025-01-01', '2026-11-13')
SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24': ('2021-01-01', '2024-12-31')}


def med(paths, lo, hi):
    M = np.array([E.met(p.loc[lo:hi]) for p in paths]); return dict(年化=np.nanmedian(M[:, 0]), 回撤=np.nanmedian(M[:, 1]), Calmar=np.nanmedian(M[:, 2]))


def runs(sim, end): return [sim.path(p, sb, end=end)[0] for sb in SEEDS for p in range(NP)]


def main():
    B = Base(); S = engine.load_spec('x_dh5'); d = pd.DatetimeIndex(B.dates); L = ['# L-192：L-191 K＝10 採用前檢查\n']
    # 一、保留集一致性（從 2024-07 起跑，讓保留集起點已有持股）
    S1 = dict(S, start='2024-07-01'); b = runs(CapSim(S1, B), HO[1]); k = runs(CapSim(S1, B, 10), HO[1])
    mb, mk = med(b, *HO), med(k, *HO)
    ok1 = not (mk['Calmar'] < mb['Calmar'] - 0.15 or mk['年化'] < mb['年化'] - 0.05)
    yr = lambda P: E.path_mean(P).loc[HO[0]:HO[1]].groupby(lambda x: x.year).apply(lambda s: (1 + s).prod() - 1)
    yb, yk = yr(b), yr(k)
    L += ['## 一、保留集一致性 2025-01-01～2026-11-13（3 種子 × 100 路徑中位數）', '| 版本 | 年化 | 回撤 | Calmar | 2025 | 2026（至 11-13） |', '|---|---|---|---|---|---|',
          f"| 基準 x_dh5 | {mb['年化']:+.1%} | {mb['回撤']:.1%} | {mb['Calmar']:.2f} | {yb.get(2025):+.1%} | {yb.get(2026):+.1%} |",
          f"| K＝10 | {mk['年化']:+.1%} | {mk['回撤']:.1%} | {mk['Calmar']:.2f} | {yk.get(2025):+.1%} | {yk.get(2026):+.1%} |",
          f"\n一致性：**{'通過（方向不相反；不算證據）' if ok1 else '不通過（警訊）'}**\n"]
    # 二、滑價 0.50%
    S2 = dict(S, costs=dict(S['costs'], slip=0.005)); end = str(END.date())
    b2 = runs(CapSim(S2, B), end); k2 = runs(CapSim(S2, B, 10), end); ok2 = True
    L += ['## 二、滑價每邊 0.50%（2005–2024）', '| 段 | 基準 | K＝10 | 差 |', '|---|---|---|---|']
    for s, (lo, hi) in SG.items():
        x, y = med(b2, lo, hi)['Calmar'], med(k2, lo, hi)['Calmar']; ok2 &= y >= x - 0.15; L.append(f'| {s} | {x:.2f} | {y:.2f} | {y - x:+.2f} |')
    L.append(f"\n滑價壓力：**{'通過' if ok2 else '不通過'}**\n")
    # 三、容量（固定名單、不含略過）
    AMT = np.asarray(B.get('AMT20'), np.float64); sim = full.FullSim(S, B)
    rd = [i for i in sim.rd if pd.Timestamp('2016-01-01') <= d[i] <= END]; rows = []
    for t in rd:
        c = sim.lists(t); n = len(c)
        if not n: continue
        top = np.sort(c[np.argsort(-sim.PF[t, c], kind='stable')[:10]]) if n > 10 else c
        for nm, cc in (('基準', c), ('K＝10', top)):
            w = 1 / max(len(cc), 10)
            for j in cc: rows.append((nm, w, AMT[t, j]))
    R = pd.DataFrame(rows, columns=['v', 'w', 'amt']).query('amt > 0'); ok3 = None
    L += ['## 三、容量（2016–2024，固定名單；部位 ÷ 20 日均成交金額）', '| 版本 | 帳戶 | 中位數 | 95 百分位 | 99 百分位 | > 5% 比例 |', '|---|---|---|---|---|---|']
    for nm in ('基準', 'K＝10'):
        s = R[R.v == nm]
        for A in (1e6, 3e6, 1e7, 3e7):
            q = s.w * A / s.amt
            L.append(f'| {nm} | {A / 1e4:,.0f} 萬 | {q.median():.2%} | {q.quantile(0.95):.2%} | {q.quantile(0.99):.2%} | {(q > 0.05).mean():.1%} |')
            if nm == 'K＝10' and A == 3e6: ok3 = q.quantile(0.99) < 0.05
    L.append(f"\n小資金（300 萬）可執行：**{'通過' if ok3 else '不通過'}**")
    ok = ok1 and ok2 and ok3
    head = f"{'三項通過，進入獨立複核' if ok else '未全部通過'}（保留集 Calmar {mk['Calmar']:.2f} vs {mb['Calmar']:.2f}、年化 {mk['年化']:+.1%} vs {mb['年化']:+.1%}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
