# L-191：x_dh5 名單 > K 檔時依 R4M 取前 K 檔（每檔 1／K）。判準見 registry_L.md L-191。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from L165 import SEEDS, NP, END, SEGS, seg
from L177 import compare, episodes_years


class CapSim(full.FullSim):
    """略過與上限都在 lists 內處理：略過用與原版相同的亂數序列（另一個 rng），Account 的略過設為 0。"""
    def __init__(self, S, B, K=None):
        super().__init__(S, B); self.K = K; self.stat = []

    def lists(self, t):
        c = super().lists(t)
        if not getattr(self, '_live', False): return c
        c = c[self._rng.random(len(c)) >= self.SKIP]; n0 = len(c)
        if self.K and n0 > self.K: c = np.sort(c[np.argsort(-self.PF[t, c], kind='stable')[:self.K]])
        self.stat.append((t, n0, len(c), n0 > (self.K or 10 ** 9))); return c

    def path(self, p=0, seed_base=1000, start=None, end=None, skip=None, offset=True):
        i0 = int(self.dates.searchsorted(pd.Timestamp(start or self.S['start'])))
        T = self.T if end is None else int(self.dates.searchsorted(pd.Timestamp(end), side='right'))
        self._rng = np.random.default_rng(seed_base + p); s0 = i0 + (p % 20 if offset else 0); self._live = True
        A = full.Account(self, 1.0, 0.0, np.random.default_rng(10 ** 6 + p)); ret = np.zeros(T)
        for i in range(s0, T): ret[i] = A.step(i, s0)
        self._live = False; return pd.Series(ret[i0:T], index=self.dates[i0:T]), A


def runs(sim): return [sim.path(p, sb, end=str(END.date()))[0] for sb in SEEDS for p in range(NP)]


def main():
    B = Base(); S = engine.load_spec('x_dh5'); d = pd.DatetimeIndex(B.dates)
    trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).loc[:END]
    base = full.FullSim(S, B); b0 = base.path(0, 1000, end=str(END.date()))[0]; b7 = base.path(7, 2000, end=str(END.date()))[0]
    c0 = CapSim(S, B); assert np.allclose(c0.path(0, 1000, end=str(END.date()))[0], b0) and np.allclose(c0.path(7, 2000, end=str(END.date()))[0], b7), 'K＝∞ 不等於基準'
    XP = runs(CapSim(S, B)); V = {}; ST = {}
    for K in (10, 12, 15, 20):
        sm = CapSim(S, B, K); V[f'K＝{K}'] = runs(sm); ST[K] = pd.DataFrame(sm.stat, columns=['t', 'n0', 'n', 'bind'])
    tl, J, T = compare(V, XP, trp, crit=False)
    tb = T['X 原版（N=10）']; dd = {k: T[k].loc['2005–15', '回撤'] - tb.loc['2005–15', '回撤'] for k in V}
    seeds = {}
    for k, v in V.items():
        sd = []
        for kx in range(len(SEEDS)):
            sl = slice(kx * NP, (kx + 1) * NP); a, b = seg(v[sl], trp), seg(XP[sl], trp)
            sd.append(tuple(a.loc[s, 'Calmar'] > b.loc[s, 'Calmar'] for s in ('2016–20', '2021–24')))
        seeds[k] = len(set(sd)) == 1
    j = J['K＝10']
    main_ok = j['dc']['2016–20'] >= 0.15 and j['dc']['2021–24'] >= 0.15 and j['p'] >= 0.8 and dd['K＝10'] >= -0.05 and seeds['K＝10']
    plat = all(J[k]['dc'][s] >= -0.15 for k in ('K＝12', 'K＝15') for s in ('2005–15', '2016–20', '2021–24'))
    ok = main_ok and plat
    L = ['# L-191：x_dh5 名單 > K 檔時依 R4 取前 K 檔（3 組種子 × 100 路徑中位數；到 2024-12-31）\n', '基準＝`x_dh5`（表中標為「X 原版（N=10）」）；K＝∞ 已驗證逐日等於基準。\n']
    L += tl
    L.append(f"\n判定：K＝10 主判準 {'過' if main_ok else '不過'}（ΔCalmar 2016–20 {j['dc']['2016–20']:+.2f}、2021–24 {j['dc']['2021–24']:+.2f}、P {j['p']:.2f}、Δ回撤 2005–15 {dd['K＝10']*100:+.1f}pt、種子一致 {'是' if seeds['K＝10'] else '否'}）；高原 {'成立' if plat else '不成立'}。")
    L.append('\n## 名單與觸發（略過後；所有路徑）\n'); L.append('| K | 略過後平均名單 | 實際平均持股 | 取前 K 觸發比例 |'); L.append('|---|---|---|---|')
    for K, s in ST.items(): L.append(f'| {K} | {s.n0.mean():.1f} | {s.n.mean():.1f} | {s.bind.mean():.0%} |')
    el, _ = episodes_years(V, XP); L += el
    head = f"{'通過（待保留集與複核）' if ok else '不通過'}（K＝10 ΔCalmar {j['dc']['2005–15']:+.2f}／{j['dc']['2016–20']:+.2f}／{j['dc']['2021–24']:+.2f}，P {j['p']:.2f}；高原{'成立' if plat else '不成立'}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=4)


if __name__ == '__main__':
    print(main()['summary'])
