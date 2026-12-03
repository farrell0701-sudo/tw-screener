# L-170：X ∩ T_ld 池集中持有，權重 1／max(n, m)：m＝5（單檔上限 20%，主）、m＝7（高原）（3 組種子 × 100 路徑；到 2024-12-31）。計 2 個變體。
# 執行：python lab/core/run.py L-170
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank, evalu as E
import L165, M264
from L165 import SEEDS, NP, END, SKIP, FEE, TAX, SLIP, SEGS, seg, combine

VERS = {'L-165（同引擎）': ('all', 10), 'X∩池 上限 20%（主）': ('pool', 5), 'X∩池 上限 14%（高原）': ('pool', 7)}


class Conc(L165.P1c):
    def __init__(self, B):
        super().__init__(B); _, _, self.pool = M264.sig_arrays(B)

    def path(self, p, v, seed_base):
        mode, m = v
        rng = np.random.default_rng(seed_base + p); s0 = self.t0 + p % 20; T = self.TEND
        RD = set(self.rd); N = self.N; OA, Cf, V, LV = self.OA, self.Cf, self.V, self.LASTV
        sh = np.zeros(N); cash = 1.0; eqp = 1.0; ret = np.zeros(T); nh = []; zero = 0; nreb = 0; ex = []; worst = []
        snap = None
        for i in range(s0, T):
            held = sh > 0
            dl = held & (i > LV)
            if dl.any():
                jj = np.nonzero(dl)[0]; cash += float((sh[jj] * Cf[LV[jj], jj]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[jj] = 0
            t = i - 1
            if t in RD and t >= s0 - 1:
                if snap is not None:
                    sj, v0, e0 = snap; ok = sh[sj] > 0
                    x_ = (sh[sj] * Cf[t, sj] - v0)[ok]
                    if ok.any() and np.isfinite(x_).any(): worst.append(float(np.nanmin(x_) / e0))
                c = self.cands(t, 20.0)
                if mode == 'pool': c = c[self.pool[t, c]]
                c = c[rng.random(len(c)) >= SKIP]
                tradable = V[i] & (OA[i] > 0)
                px = np.where(tradable, OA[i], Cf[t])
                held = sh > 0
                eq = cash + float((sh[held] * px[held]).sum())
                n = len(c); w = 1.0 / max(n, m) if n else 0.0
                tgt = np.zeros(N); tgt[c] = w * eq / np.where(px[c] > 0, px[c], np.nan); tgt = np.nan_to_num(tgt)
                tgt[c[~tradable[c]]] = 0.0
                keep = held & ~tradable
                tgt[keep] = sh[keep]
                d = tgt - sh
                sell = (d < 0) & tradable
                cash += float((-d[sell] * OA[i, sell]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[sell] = tgt[sell]
                buy = (d > 0) & tradable
                if buy.any():
                    cost = d[buy] * OA[i, buy] * (1 + SLIP) / (1 - FEE); tot = float(cost.sum())
                    sc = min(1.0, cash / tot) if tot > 0 else 0.0
                    sh[buy] += d[buy] * sc; cash -= tot * sc
                newh = sh > 0; nh.append(int(newh.sum())); zero += int(n == 0); nreb += 1
                sj = np.nonzero(newh)[0]; pv_ = np.where(tradable[sj], OA[i, sj], Cf[t, sj]); snap = (sj, sh[sj] * pv_, cash + float((sh[sj] * pv_).sum()))
            held = sh > 0
            val = float((sh[held] * Cf[i, held]).sum()); eq = cash + val
            ex.append(val / eq if eq > 0 else 0.0)
            ret[i] = eq / eqp - 1; eqp = eq
        return pd.Series(ret[self.t0:T], index=self.dates[self.t0:T]), (float(np.mean(nh)), zero / max(nreb, 1), float(np.mean(ex)), float(np.min(worst)) if worst else np.nan)


def main():
    B = Base(); S = Conc(B); trp = pd.Series(B.get('TAIEX_TR_RET'), index=B.dates).loc[:END]
    RES = {}
    for nm, v in VERS.items():
        R = [S.path(p, v, sb) for sb in SEEDS for p in range(NP)]
        X = np.array([x for _, x in R])
        RES[nm] = dict(paths=[r for r, _ in R], nh=X[:, 0].mean(), zero=X[:, 1].mean(), ex=X[:, 2].mean(), worst=np.nanmedian(X[:, 3]))
    T = {nm: seg(r['paths'], trp) for nm, r in RES.items()}
    base = 'L-165（同引擎）'
    L = ['# L-170：X ∩ T_ld 池集中持有（3 組種子 × 100 路徑中位數；評估到 2024-12-31）\n',
         '| 版本 | ' + ' | '.join(SEGS) + ' | 平均持股數 | 0 檔月份 | 平均曝險 | 最差單檔單月貢獻（路徑中位數） |', '|' + '---|' * (len(SEGS) + 5)]
    for nm, t in T.items():
        r = RES[nm]
        L.append(f'| {nm} | ' + ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}" for s in SEGS)
                 + f" | {r['nh']:.1f} | {r['zero']:.0%} | {r['ex']:.0%} | {r['worst']:.1%} |")
    L.append('\n格式：年化／最大回撤／Calmar。\n')
    bmp = E.path_mean(RES[base]['paths']); series = {'L165 同引擎': bmp}
    L.append('| 版本 | ΔCalmar 2005–15 | 2016–20 | 2021–24 | 2016–24 | P | Δ回撤 2005–15 | 種子方向（2016–20／2021–24） |'); L.append('|---|---|---|---|---|---|---|---|')
    out = {}
    for nm in list(VERS)[1:]:
        dc = {s: T[nm].loc[s, 'Calmar'] - T[base].loc[s, 'Calmar'] for s in SEGS}
        pv = E.boot_p(E.path_mean(RES[nm]['paths']), bmp, lo='2016-01-01', hi='2024-12-31')
        ddd = T[nm].loc['2005–15', '回撤'] - T[base].loc['2005–15', '回撤']; sd = []
        for kx in range(len(SEEDS)):
            sl = slice(kx * NP, (kx + 1) * NP); a, b = seg(RES[nm]['paths'][sl], trp), seg(RES[base]['paths'][sl], trp)
            sd.append(''.join('+' if a.loc[s, 'Calmar'] > b.loc[s, 'Calmar'] else '−' for s in ('2016–20', '2021–24')))
        out[nm] = (dc, pv, ddd); series[nm] = E.path_mean(RES[nm]['paths'])
        L.append(f"| {nm} | {dc['2005–15']:+.2f} | {dc['2016–20']:+.2f} | {dc['2021–24']:+.2f} | {dc['2016–24']:+.2f} | {pv:.2f} | {ddd * 100:+.1f}pt | {' '.join(sd)} |")
    k1, k2 = list(VERS)[1:]
    dc, pv, ddd = out[k1]; dc2 = out[k2][0]
    main_ok = dc['2016–20'] >= 0.15 and dc['2021–24'] >= 0.15 and pv >= 0.8 and ddd >= -0.05
    plat = dc2['2016–20'] >= 0 and dc2['2021–24'] >= 0
    J = ('通過（待保留集驗收）' if plat else '主版本過但高原脆弱') if main_ok else '不通過'
    L.append(f'\n- 判定：主版本 {"✓" if main_ok else "✗"}、高原 {"✓" if plat else "✗"} → **{J}**')
    mix = rank.MixSim(engine.load_spec('small_combo'), B); BM = []
    for sb in SEEDS: BM += [p.loc[:END] for p in mix.run(NP, seed_base=sb, end=S.TEND)['paths']]
    tb = seg(BM, trp); bm = E.path_mean(BM)
    L.append('\n## 參考：L-109 第二關（新基準＋本策略，等風險；Calmar）\n')
    L.append('| 組合 | ' + ' | '.join(SEGS) + ' | P（2016–24） |'); L.append('|' + '---|' * (len(SEGS) + 2))
    L.append('| 新基準 | ' + ' | '.join(f"{tb.loc[s,'Calmar']:.2f}" for s in SEGS) + ' | |')
    for nm in VERS:
        Cm = [combine(s_, b_, 'er')[0] for s_, b_ in zip(RES[nm]['paths'], BM)]; tc = seg(Cm, trp)
        L.append(f'| ＋{nm} | ' + ' | '.join(f"{tc.loc[s,'Calmar']:.2f}" for s in SEGS) + f" | {E.boot_p(E.path_mean(Cm), bm, lo='2016-01-01', hi='2024-12-31'):.2f} |")
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = pd.DataFrame({nm: yr(E.path_mean(RES[nm]['paths'])) for nm in VERS})
    L.append('\n## 年度報酬（路徑平均）\n'); L.append('| 年 | ' + ' | '.join(VERS) + ' |'); L.append('|' + '---|' * (len(VERS) + 1))
    for y_, r in Y.iterrows(): L.append(f'| {y_} | ' + ' | '.join(f'{x:+.1%}' for x in r) + ' |')
    head = f"{J}（Calmar " + '；'.join(f"{nm} " + '／'.join(f"{T[nm].loc[s,'Calmar']:.2f}" for s in ('2005–15', '2016–20', '2021–24')) for nm in VERS) + '）'
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series=series, n_variants=2)


if __name__ == '__main__':
    print(main()['summary'])
