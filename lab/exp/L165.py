# L-165：營收創高池 × W%R50 < 20，單檔上限 10%（L-109 第一＋第二關；3 組種子 × 100 路徑；評估到 2024-12-31）。計 3 個變體。
# 執行：python lab/core/run.py L-165
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank, evalu as E
import M180, M120   # M180 匯入時修正 date 欄型別

SEEDS = (1000, 2000, 3000); NP = 100; END = pd.Timestamp('2024-12-31'); SKIP = 0.2
FEE, TAX, SLIP = 0.00085, 0.003, 0.0015
SEGS = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'),
        '2021–24': ('2021-01-01', '2024-12-31'), '2016–24': ('2016-01-01', '2024-12-31')}


def wr50(B):
    f = LAB / 'cache' / f'L165_wr50_{B.stamp}.npy'
    if f.exists(): return np.load(f)
    V = np.asarray(B.F['VALID'], bool)
    H, L, C = (np.asarray(B.F[k], np.float64) for k in ('HA', 'LA', 'CA'))
    W = np.full(C.shape, np.nan)
    for j in range(C.shape[1]):
        ix = np.nonzero(V[:, j] & np.isfinite(C[:, j]))[0]
        if len(ix) < 50: continue
        hh = pd.Series(H[ix, j]).rolling(50).max().values; ll = pd.Series(L[ix, j]).rolling(50).min().values; c = C[ix, j]
        with np.errstate(all='ignore'): W[ix, j] = np.where(hh > ll, 100 * (hh - c) / (hh - ll), np.nan)
    np.save(f, W); return W


class P1c:
    def __init__(self, B):
        self.B = B; d = B.dates; self.dates = d
        self.TEND = int(d.searchsorted(END, side='right'))            # 只模擬到 2024-12-31
        self.t0 = int(d.searchsorted(pd.Timestamp('2005-01-01')))
        self.U = np.asarray(B.get('U'), bool); self.V = np.asarray(B.get('VALID'), bool)
        self.OA = np.asarray(B.get('OA'), np.float64); self.Cf = np.nan_to_num(np.asarray(B.get('CAff'), np.float64))
        self.LASTV = np.asarray(B.get('LASTV')); self.N = B.N
        self.W = wr50(B)
        R4 = M120.rev_factors()['R4 營收創高']; R4.columns = R4.columns.astype(str)
        ds = pd.Series(d, index=d); s = ds[ds.dt.day > 10]
        self.rd = [d.get_loc(x) for x in s.groupby(s.dt.to_period('M')).min() if pd.Timestamp('2004-12-01') <= x <= END]
        self.R = {}
        for t in self.rd:
            m = d[t].to_period('M') - 1
            if m not in R4.index: self.R[t] = np.array([], int); continue
            r = R4.loc[m].reindex(B.keys).to_numpy(np.float64); jj = np.nonzero(self.U[t] & np.isfinite(r))[0]
            if len(jj) <= 50: self.R[t] = np.array([], int); continue
            q = np.quantile(r[jj], 0.9); self.R[t] = jj[r[jj] >= q]

    def cands(self, t, ver):
        R = self.R[t]
        if ver == 'P0': return R
        w = self.W[t, R]; return R[np.isfinite(w) & (w < ver)]

    def path(self, p, ver, seed_base):
        rng = np.random.default_rng(seed_base + p); s0 = self.t0 + p % 20; T = self.TEND
        RD = set(self.rd); N = self.N; OA, Cf, V, LV = self.OA, self.Cf, self.V, self.LASTV
        sh = np.zeros(N); cash = 1.0; eqp = 1.0; ret = np.zeros(T); ntr = 0; held_prev = np.zeros(N, bool)
        for i in range(s0, T):
            held = sh > 0
            dl = held & (i > LV)
            if dl.any():
                jj = np.nonzero(dl)[0]; cash += float((sh[jj] * Cf[LV[jj], jj]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[jj] = 0
            t = i - 1
            if t in RD and t >= s0 - 1:
                c = self.cands(t, ver); c = c[rng.random(len(c)) >= SKIP]
                tradable = V[i] & (OA[i] > 0)
                px = np.where(tradable, OA[i], Cf[t])
                held = sh > 0
                eq = cash + float((sh[held] * px[held]).sum())
                n = len(c); w = 1.0 / (n if ver == 'P0' else max(n, 10)) if n else 0.0
                tgt = np.zeros(N); tgt[c] = w * eq / np.where(px[c] > 0, px[c], np.nan); tgt = np.nan_to_num(tgt)
                tgt[c[~tradable[c]]] = 0.0
                keep = held & ~tradable                      # 停牌持股不動
                tgt[keep] = sh[keep]
                d = tgt - sh
                sell = (d < 0) & tradable
                cash += float((-d[sell] * OA[i, sell]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[sell] = tgt[sell]
                buy = (d > 0) & tradable
                if buy.any():
                    cost = d[buy] * OA[i, buy] * (1 + SLIP) / (1 - FEE); tot = float(cost.sum())
                    sc = min(1.0, cash / tot) if tot > 0 else 0.0
                    sh[buy] += d[buy] * sc; cash -= tot * sc
                newh = sh > 0; ntr += int((newh & ~held).sum())
            held = sh > 0
            eq = cash + float((sh[held] * Cf[i, held]).sum())
            ret[i] = eq / eqp - 1; eqp = eq
        return pd.Series(ret[self.t0:T], index=self.dates[self.t0:T]), ntr

    def run(self, ver, seed_base):
        R = [self.path(p, ver, seed_base) for p in range(NP)]
        return [r for r, _ in R], sum(n for _, n in R)


def seg(paths, trp):
    rows = {}
    for nm, (lo, hi) in SEGS.items():
        M = np.array([E.met(p.loc[lo:hi]) for p in paths]); tr = E.met(trp.loc[lo:hi])[0]
        rows[nm] = dict(年化=np.nanmedian(M[:, 0]), 回撤=np.nanmedian(M[:, 1]), Calmar=np.nanmedian(M[:, 2]), Sharpe=np.nanmedian(M[:, 3]),
                        超額=np.nanmedian(M[:, 0] - tr))
    return pd.DataFrame(rows).T


def combine(s, b, mode):
    s, b = s.align(b, fill_value=0)
    if isinstance(mode, float): return (1 - mode) * b + mode * s, mode
    vs = s.rolling(250, min_periods=60).std(); vb = b.rolling(250, min_periods=60).std()
    w = (1 / vs) / (1 / vs + 1 / vb); w = w.groupby(w.index.to_period('M')).transform('first').shift(1).fillna(0)
    return (1 - w) * b + w * s, float(w.loc['2006':].mean())


def main():
    B = Base(); S = P1c(B); trp = pd.Series(B.get('TAIEX_TR_RET'), index=B.dates).loc[:END]
    VERS = {'P0 營收池全部等權（參考）': 'P0', 'P1c 主 W%R<20': 20.0, 'P1c 高原 W%R<10': 10.0, 'P1c 高原 W%R<30': 30.0}
    RES = {}
    for nm, v in VERS.items():
        ps, nt = [], 0
        for sb in SEEDS:
            a, n = S.run(v, sb); ps += a; nt += n
        RES[nm] = dict(paths=ps, ntr=nt / len(SEEDS) / NP)
    mix = rank.MixSim(engine.load_spec('small_combo'), B); BM = []
    for sb in SEEDS: BM += [p.loc[:END] for p in mix.run(NP, seed_base=sb, end=S.TEND)['paths']]
    L = ['# L-165 營收創高池 × W%R50<20，單檔上限 10%（3 組種子 × 100 路徑中位數；評估到 2024-12-31）\n',
         '| 版本 | ' + ' | '.join(SEGS) + ' | 每路徑進場筆數 |', '|' + '---|' * (len(SEGS) + 2)]
    T = {nm: seg(r['paths'], trp) for nm, r in RES.items()}
    for nm, t in T.items():
        L.append(f'| {nm} | ' + ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}／超額 {t.loc[s,'超額']:+.1%}" for s in SEGS) + f" | {RES[nm]['ntr']:.0f} |")
    tb = seg(BM, trp)
    L.append('| 新基準 small_combo | ' + ' | '.join(f"{tb.loc[s,'年化']:+.1%}／{tb.loc[s,'回撤']:.1%}／{tb.loc[s,'Calmar']:.2f}" for s in SEGS) + ' | |')
    L.append('| 加權報酬指數 TR | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*E.met(trp.loc[lo:hi])[:3]) for lo, hi in SEGS.values()) + ' | |')
    L.append('\n格式：年化／最大回撤／Calmar／相對 TR 年化超額。')
    main_, p0 = 'P1c 主 W%R<20', 'P0 營收池全部等權（參考）'
    # 判斷零
    s3 = ('2005–15', '2016–20', '2021–24')
    d0 = {s: T[main_].loc[s, 'Calmar'] - T[p0].loc[s, 'Calmar'] for s in s3}
    seeds_ok = []
    for k, sb in enumerate(SEEDS):
        sl = slice(k * NP, (k + 1) * NP); a, b = seg(RES[main_]['paths'][sl], trp), seg(RES[p0]['paths'][sl], trp)
        seeds_ok.append({s: a.loc[s, 'Calmar'] - b.loc[s, 'Calmar'] for s in s3})
    J0 = all(v >= 0.15 for v in d0.values()) and all(all(v > 0 for v in x.values()) for x in seeds_ok)
    L.append('\n## 判斷零（主版本 − P0 的 Calmar，三段都 ≥ +0.15 且三組種子同向）')
    L.append('- 合併：' + '；'.join(f'{s} {v:+.2f}' for s, v in d0.items()))
    for sb, x in zip(SEEDS, seeds_ok): L.append(f'- 種子 {sb}：' + '；'.join(f'{s} {v:+.2f}' for s, v in x.items()))
    L.append(f"- **{'通過' if J0 else '不通過'}**")
    # 判斷一
    ex = lambda nm: (T[nm].loc['2005–15', '超額'], T[nm].loc['2016–24', '超額'])
    a1 = all(v > 0 for v in ex(main_)); b1 = all(all(v > 0 for v in ex(x)) for x in ('P1c 高原 W%R<10', 'P1c 高原 W%R<30')); c1 = RES[main_]['ntr'] >= 100
    J1 = a1 and b1 and c1
    L.append('\n## 判斷一（L-109 第一關：相對 TR 年化超額 2005–15、2016–24 > 0；高原也 > 0；交易數 ≥ 100）')
    L.append(f"- 主：{ex(main_)[0]:+.1%}｜{ex(main_)[1]:+.1%} {'✓' if a1 else '✗'}；高原 <10 {ex('P1c 高原 W%R<10')[0]:+.1%}｜{ex('P1c 高原 W%R<10')[1]:+.1%}、<30 {ex('P1c 高原 W%R<30')[0]:+.1%}｜{ex('P1c 高原 W%R<30')[1]:+.1%} {'✓' if b1 else '✗'}；每路徑進場 {RES[main_]['ntr']:.0f} 筆 {'✓' if c1 else '✗'} → **{'通過' if J1 else '不通過'}**")
    # 判斷二
    L.append('\n## 判斷二（L-109 第二關：新基準＋本策略，逐路徑配對；Calmar（年化））\n')
    L.append('| 組合 | ' + ' | '.join(SEGS) + ' | 2005–15 回撤 | P（2016–24） | 平均權重 |'); L.append('|' + '---|' * (len(SEGS) + 4))
    L.append('| 新基準 | ' + ' | '.join(f"{tb.loc[s,'Calmar']:.2f}（{tb.loc[s,'年化']:.1%}）" for s in SEGS) + f" | {tb.loc['2005–15','回撤']:.1%} | | |")
    bm = E.path_mean(BM); J2 = None; series = {}
    for mode, lab in (('er', '等風險（主）'), (0.1, '固定 10%'), (0.2, '固定 20%')):
        Cm, ws = [], []
        for s_, b_ in zip(RES[main_]['paths'], BM):
            c, w = combine(s_, b_, mode); Cm.append(c); ws.append(w)
        tc = seg(Cm, trp); pv = E.boot_p(E.path_mean(Cm), bm, lo='2016-01-01', hi='2024-12-31')
        L.append(f'| ＋{lab} | ' + ' | '.join(f"{tc.loc[s,'Calmar']:.2f}（{tc.loc[s,'年化']:.1%}）" for s in SEGS) + f" | {tc.loc['2005–15','回撤']:.1%} | {pv:.2f} | {np.mean(ws):.0%} |")
        if mode == 'er':
            J2 = all(tc.loc[s, 'Calmar'] > tb.loc[s, 'Calmar'] for s in ('2016–20', '2021–24')) and pv >= 0.8 and tc.loc['2005–15', '回撤'] >= tb.loc['2005–15', '回撤'] - 0.05
            series['合併（等風險）'] = E.path_mean(Cm)
    L.append(f"\n- 判斷二（等風險主版本）：**{'通過' if J2 else '不通過'}**")
    # 分散檢查
    pm = E.path_mean(RES[main_]['paths']); bmm = bm.groupby(bm.index.to_period('M')).apply(lambda x: (1 + x).prod() - 1)
    pmm = pm.groupby(pm.index.to_period('M')).apply(lambda x: (1 + x).prod() - 1); worst = bmm[bmm <= bmm.quantile(0.1)].index
    dd = (1 + bm).cumprod(); dd = dd / dd.cummax() - 1; m5 = dd < -0.05
    L.append('\n## 分散檢查（必報）')
    L.append(f'- 日報酬相關（全期）：{pm.corr(bm):.2f}；新基準回撤 > 5% 期間相關：{pm[m5].corr(bm[m5]):.2f}')
    L.append(f'- 新基準最差 10% 月份：新基準平均 {bmm.reindex(worst).mean():+.1%}，本策略平均 {pmm.reindex(worst).mean():+.1%}')
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    ys, yb = yr(pm), yr(bm); yt = yr(trp.loc['2005':])
    L.append('\n## 年度報酬（路徑平均）\n\n| 年 | 本策略 | 新基準 | TR |\n|---|---|---|---|')
    L += [f'| {y} | {ys[y]:+.1%} | {yb[y]:+.1%} | {yt.get(y, np.nan):+.1%} |' for y in ys.index]
    series['L165 主'] = pm; series['新基準'] = bm
    head = f"判斷零 {'過' if J0 else '不過'}、第一關 {'過' if J1 else '不過'}、第二關 {'過' if J2 else '不過'}（主版本 Calmar " + '／'.join(f"{T[main_].loc[s,'Calmar']:.2f}" for s in s3) + '）'
    return dict(summary='\n'.join(L) + '\n', headline=head, series=series, n_variants=3)


if __name__ == '__main__':
    print(main()['summary'])
