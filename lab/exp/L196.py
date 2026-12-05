# L-196：x_dh5 長抱＋離高出場（每月換股日：新名單 ∪ 已持有且距 52 週高 ≥ −k）。判準見 registry_L.md L-196。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from L165 import SEEDS, NP, END, seg
from L177 import compare
from L191 import CapSim

HO = ('2025-01-01', '2026-11-13')
KS = (0.10, 0.15, 0.20)


class HAcc(full.Account):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw); self.st = []

    def step(self, i, s0):
        self.sim._held = np.nonzero(self.sh > 0)[0]
        n_log = len(self.log); r = super().step(i, s0)
        sv = sum(q * px for (_, side, _, q, px, _) in self.log[n_log:] if side == '賣')
        held = self.sh > 0; eq = self.eqp
        self.st.append((i, sv / eq if eq > 0 else 0.0, self.cash / eq if eq > 0 else 1.0, int(held.sum())))
        return r


class HoldSim(CapSim):
    def __init__(self, S, B, k=None):
        super().__init__(S, B); self.k = k; self.DH = np.asarray(B.get('DHC250'), np.float64); self.hstat = []

    def lists(self, t):
        c = super().lists(t)
        if not getattr(self, '_live', False) or self.k is None: return c
        h = self._held; keep = h[np.isfinite(self.DH[t, h]) & (self.DH[t, h] >= -self.k)]
        u = np.union1d(c, keep).astype(int); self.hstat.append((t, len(c), len(keep), len(u))); return u

    def path(self, p=0, seed_base=1000, start=None, end=None, skip=None, offset=True):
        i0 = int(self.dates.searchsorted(pd.Timestamp(start or self.S['start'])))
        T = self.T if end is None else int(self.dates.searchsorted(pd.Timestamp(end), side='right'))
        self._rng = np.random.default_rng(seed_base + p); s0 = i0 + (p % 20 if offset else 0); self._live = True; self._held = np.array([], int)
        A = HAcc(self, 1.0, 0.0, np.random.default_rng(10 ** 6 + p)); ret = np.zeros(T)
        for i in range(s0, T): ret[i] = A.step(i, s0)
        self._live = False; return pd.Series(ret[i0:T], index=self.dates[i0:T]), A


def runs(sim, end, start=None):
    R, ST, LG = [], [], []
    for sb in SEEDS:
        for p in range(NP):
            r, A = sim.path(p, sb, end=end, start=start); R.append(r); ST.append(A.st); LG.append(A.log)
    return R, ST, LG


def stats(sim, ST, LG, d, bear, lo, hi):
    tov, cash, cashb, nh, hold = [], [], [], [], []
    ilo, ihi = d.searchsorted(pd.Timestamp(lo)), d.searchsorted(pd.Timestamp(hi), side='right')
    for st, lg in zip(ST, LG):
        s = pd.DataFrame(st, columns=['i', 'sv', 'cash', 'nh']); s = s[(s.i >= ilo) & (s.i < ihi)]
        yrs = len(s) / 245; tov.append(s.sv.sum() / yrs); cash.append(s.cash.mean()); nh.append(s.nh.mean())
        b = bear[s.i.to_numpy()]; cashb.append(s.cash[b].mean() if b.any() else np.nan)
        op = {}; dur = []
        for (dt, side, j, q, px, why) in lg:
            if side == '買' and j not in op: op[j] = dt
            elif side == '賣' and why in ('換股', '下市（最後有效日收盤）') and j in op: dur.append((dt - op.pop(j)).days / 30.4)
        hold.append(np.mean(dur) if dur else np.nan)
    return dict(換手=np.median(tov), 現金=np.median(cash), 空頭現金=np.nanmedian(cashb), 檔數=np.median(nh), 持有月=np.nanmedian(hold))


def main():
    B = Base(); S = engine.load_spec('x_dh5'); d = pd.DatetimeIndex(B.dates); end = str(END.date())
    trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).loc[:END]
    bear = np.nan_to_num(np.asarray(B.get('BEAR_BULLLINE'), np.float64)) > 0
    base = full.FullSim(S, B); b0 = base.path(0, 1000, end=end)[0]; b7 = base.path(7, 2000, end=end)[0]
    h0 = HoldSim(S, B, None)
    assert np.allclose(h0.path(0, 1000, end=end)[0], b0) and np.allclose(h0.path(7, 2000, end=end)[0], b7), '持有規則關閉時不等於基準'
    XP, XS, XL = runs(HoldSim(S, B, None), end); V, VS, VL, SIM = {}, {}, {}, {}
    for k in KS:
        sm = HoldSim(S, B, k); nm = f'k＝{k:.0%}'; V[nm], VS[nm], VL[nm] = runs(sm, end); SIM[nm] = sm
    tl, J, T = compare(V, XP, trp, crit=False)
    tb = T['X 原版（N=10）']
    L = ['# L-196：x_dh5 長抱＋離高出場（3 組種子 × 100 路徑中位數；到 2024-12-31）\n', '基準＝`x_dh5`（表中「X 原版（N=10）」）；持有規則關閉時已驗證逐日等於基準。\n'] + tl
    # 換手與持有統計
    sb = stats(None, XS, XL, d, bear, '2005-01-01', end)
    L += ['\n## 換手與持有（2005–2024，100 路徑 × 3 種子中位數）', '| 版本 | 年換手（賣出 ÷ 權益） | 換手變化 | 平均持股檔數 | 平均現金 | 多空點之下平均現金 | 平均持有月數 |', '|---|---|---|---|---|---|---|',
          f"| 基準 | {sb['換手']:.1f} 倍 | — | {sb['檔數']:.1f} | {sb['現金']:.0%} | {sb['空頭現金']:.0%} | {sb['持有月']:.1f} |"]
    SS = {}
    for nm in V:
        s = stats(None, VS[nm], VL[nm], d, bear, '2005-01-01', end); SS[nm] = s
        L.append(f"| {nm} | {s['換手']:.1f} 倍 | {s['換手'] / sb['換手'] - 1:+.0%} | {s['檔數']:.1f} | {s['現金']:.0%} | {s['空頭現金']:.0%} | {s['持有月']:.1f} |")
    # 年度
    yr = lambda P: E.path_mean(P).groupby(lambda x: x.year).apply(lambda s: (1 + s).prod() - 1)
    yb = yr(XP); L += ['\n## 指定年度報酬（路徑平均）', '| 版本 | 2008 | 2011 | 2015 | 2018 | 2022 |', '|---|---|---|---|---|---|',
                       '| 基準 | ' + ' | '.join(f'{yb.get(y, np.nan):+.1%}' for y in (2008, 2011, 2015, 2018, 2022)) + ' |']
    for nm in V:
        yv = yr(V[nm]); L.append(f'| {nm} | ' + ' | '.join(f'{yv.get(y, np.nan):+.1%}' for y in (2008, 2011, 2015, 2018, 2022)) + ' |')
    # 判定
    def okf(nm):
        t = T[nm]; dc = {s: t.loc[s, 'Calmar'] - tb.loc[s, 'Calmar'] for s in ('2005–15', '2016–20', '2021–24')}
        ddd = t.loc['2005–15', '回撤'] - tb.loc['2005–15', '回撤']; return all(v >= -0.15 for v in dc.values()) and ddd >= -0.05, dc, ddd
    seeds = {}
    for nm in V:
        sd = []
        for kx in range(len(SEEDS)):
            sl = slice(kx * NP, (kx + 1) * NP); a, b = seg(V[nm][sl], trp), seg(XP[sl], trp)
            sd.append(tuple(('0' if abs(a.loc[s, 'Calmar'] - b.loc[s, 'Calmar']) <= 0.15 else ('+' if a.loc[s, 'Calmar'] > b.loc[s, 'Calmar'] else '−')) for s in ('2016–20', '2021–24')))
        seeds[nm] = not any(any(s_[q] == '+' for s_ in sd) and any(s_[q] == '−' for s_ in sd) for q in range(2))
    m = 'k＝10%'; ok1, dc, ddd = okf(m); tov_ok = SS[m]['換手'] / sb['換手'] - 1 <= -0.30
    plat = any(okf(n)[0] for n in ('k＝15%', 'k＝20%'))
    ok = ok1 and tov_ok and seeds[m] and plat
    L += ['\n## 判定（主版本 k＝10%）', f"- ①三段 Calmar 不低於基準 0.15 以上：{'✓' if all(v >= -0.15 for v in dc.values()) else '✗'}（" + '、'.join(f'{s} {v:+.2f}' for s, v in dc.items()) + '）',
          f"- ②2005–15 回撤不加深 > 5pt：{'✓' if ddd >= -0.05 else '✗'}（{ddd * 100:+.1f}pt）",
          f"- ③年換手降 ≥ 30%：{'✓' if tov_ok else '✗'}（{SS[m]['換手'] / sb['換手'] - 1:+.0%}）",
          f"- ④三組種子方向一致：{'✓' if seeds[m] else '✗'}", f"- 高原（k＝15%／20% 至少一個滿足①②）：{'✓' if plat else '✗'}",
          f"\n**{'通過 → 待前瞻保留集驗收＋獨立複核' if ok else '不通過'}**"]
    # 容量（2016–24；用主版本第一條路徑的名單紀錄）
    AMT = np.asarray(B.F['AMT20'], np.float64); rows = []
    for nm, sm in (('基準', None), (m, SIM[m])):
        if sm is None:
            for t in [i for i in base.rd if pd.Timestamp('2016-01-01') <= d[i] <= END]:
                c = base.lists(t); w = 1 / max(len(c), 10)
                for j in c: rows.append((nm, w, AMT[t, j]))
        else:
            sm2 = HoldSim(S, B, sm.k); sm2._cap = []
            orig = sm2.lists
            def capl(t, _o=orig, _s=sm2):
                u = _o(t)
                if getattr(_s, '_live', False) and pd.Timestamp('2016-01-01') <= d[t] <= END:
                    w = 1 / max(len(u), 10); _s._cap += [(nm, w, AMT[t, j]) for j in u]
                return u
            sm2.lists = capl; sm2.path(0, 1000, end=end, skip=0.0); rows += sm2._cap
    R = pd.DataFrame(rows, columns=['v', 'w', 'amt']).query('amt > 0')
    L += ['\n## 容量（2016–2024；部位 ÷ 20 日均成交金額）', '| 版本 | 帳戶 | 中位數 | 99 百分位 |', '|---|---|---|---|']
    for nm in R.v.unique():
        s = R[R.v == nm]
        for A in (3e6, 1e7): q = s.w * A / s.amt; L.append(f'| {nm} | {A / 1e4:,.0f} 萬 | {q.median():.2%} | {q.quantile(0.99):.2%} |')
    # 保留集一致性
    S1 = dict(S, start='2024-07-01'); hb = runs(HoldSim(S1, B, None), HO[1])[0]; hk = runs(HoldSim(S1, B, 0.10), HO[1])[0]
    met = lambda P: np.nanmedian(np.array([E.met(p.loc[HO[0]:HO[1]]) for p in P]), axis=0)
    mb, mk = met(hb), met(hk)
    L += ['\n## 保留集一致性 2025-01～2026-11-13（已在 L-182 用過；方向相反＝警訊，同向不算證據）', '| 版本 | 年化 | 回撤 | Calmar |', '|---|---|---|---|',
          f'| 基準 | {mb[0]:+.1%} | {mb[1]:.1%} | {mb[2]:.2f} |', f'| k＝10% | {mk[0]:+.1%} | {mk[1]:.1%} | {mk[2]:.2f} |']
    head = f"{'通過' if ok else '不通過'}：k＝10% ΔCalmar " + '／'.join(f'{v:+.2f}' for v in dc.values()) + f"、換手 {SS[m]['換手'] / sb['換手'] - 1:+.0%}"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=3)


if __name__ == '__main__':
    print(main()['summary'])
