# M-480：X2 兩因子版 A1——前 10 中離 250 日高 > 5% 者（F）改持現金：訊號層。判準見 registry_M.md M-480。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine
from L191 import CapSim
from M475 import block_ci

END = pd.Timestamp('2024-11-24'); COST = 0.0077


def episodes(eq, k=3):
    """eq：月淨值序列；回傳最深 k 段互不重疊回撤 (peak, trough)"""
    out = []; mask = pd.Series(False, index=eq.index)
    for _ in range(k):
        e = eq.copy(); e[mask] = np.nan
        best = None
        pk = None; pv = -np.inf
        for i, (dt, v) in enumerate(e.items()):
            if np.isnan(v): pk = None; pv = -np.inf; continue
            if v > pv: pv, pk = v, dt
            dd = v / pv - 1
            if best is None or dd < best[0]: best = (dd, pk, dt)
        if best is None: break
        dd, p, tr = best; out.append((p, tr, dd))
        rec = eq.loc[tr:][eq.loc[tr:] >= eq.loc[p]]; end = rec.index[0] if len(rec) else eq.index[-1]
        mask.loc[p:end] = True
    return out


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    S = dict(engine.load_spec('x_dh5'), start='2005-01-01', filters=[], pool={'factor': 'R4M', 'top_pct': 0.10, 'min_universe': 50})
    sim = CapSim(S, B, 10); U = sim.U
    R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64)
    V = np.asarray(B.F['VALID'], bool); CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64)
    af = np.where(CA > 0, Cf / CA, np.nan); OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan)
    OAf = pd.DataFrame(OA).ffill().to_numpy(); LU = np.asarray(B.get('LUL'), bool)
    odd = pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 1).to_numpy()
    trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).fillna(0)
    rd = [t for t in sim.rd if d[t] >= pd.Timestamp('2005-01-01') and d[t] <= END]
    rows = []; mon = []
    for a, t in enumerate(rd[:-1]):
        t1 = rd[a + 1]; jj = np.nonzero(U[t])[0]
        f = pd.DataFrame({'a': R4[t, jj], 'b': DH[t, jj]}, index=jj).dropna()
        if len(f) < 200: continue
        top = f.rank(pct=True).mean(axis=1).sort_values(ascending=False).index[:10]
        mk = (1 + trp.iloc[t + 1:t1 + 1]).prod() - 1; rr = []
        for j in top:
            px = OA[t + 1, j]
            if LU[t + 1, j] or not np.isfinite(px): r = np.nan
            else: r = OAf[t1 + 1, j] / px - 1 - COST
            x50 = OAf[min(T - 1, t + 51), j] / px - 1 - COST if np.isfinite(px) and not LU[t + 1, j] else np.nan
            rows.append(dict(date=d[t], j=j, odd=odd[j], dh=DH[t, j], r=r, r50=x50, mkt=mk)); rr.append(0.0 if np.isnan(r) else r)
        mon.append((d[t], np.mean(rr)))
    D = pd.DataFrame(rows); D['yr'] = D.date.dt.year
    M = pd.Series(dict(mon)); eq = (1 + M).cumprod()
    EP = episodes(eq, 3)
    L = ['# M-480：X2 兩因子 A1 訊號層（前 10 中離 250 日高 > k 者改現金）\n', '## 回撤段（兩因子簡化月序列、全部代碼、先固定）']
    for p, tr, dd in EP: L.append(f'- {p.date()} → {tr.date()}：{dd:.1%}')
    def ep_mask(dates, eps): 
        m = np.zeros(len(dates), bool)
        for p, tr, _ in eps: m |= (dates > p) & (dates <= tr)
        return m
    sets = {'探索：奇數 2005–15': D[D.odd & (D.yr <= 2015)], '確認：偶數 2005–2024-11': D[~D.odd], '附：奇數 2016–24': D[D.odd & (D.yr >= 2016)]}
    eps_of = {'探索：奇數 2005–15': [e for e in EP if e[1].year <= 2015], '確認：偶數 2005–2024-11': EP, '附：奇數 2016–24': [e for e in EP if e[0].year >= 2016]}
    R = {}
    for k in (0.05, 0.03, 0.08):
        L.append(f'\n# k＝{k:.0%}' + ('（主）' if k == 0.05 else '（只報）'))
        for nm, X in sets.items():
            X = X.assign(F=X.dh < -k); F, K = X[X.F], X[~X.F]
            em = ep_mask(X.date.values, eps_of[nm]); XE = X[em]
            lossF = XE[XE.F].r.fillna(0).sum() / 10; lossA = XE.r.fillna(0).sum() / 10; slot = XE.F.mean() if len(XE) else np.nan
            share = lossF / lossA if lossA < 0 else np.nan
            ltF, ltK = (F.r <= -0.15).mean(), (K.r <= -0.15).mean()
            dn = X[X.mkt <= -0.05]; dF = dn[dn.F].r.mean()
            fm = F.groupby(F.date).r.mean(); ci = block_ci(fm.dropna().to_numpy()) if len(fm.dropna()) > 10 else (np.nan, np.nan)
            ok1 = bool(share >= 0.5 and share >= 1.5 * slot) if np.isfinite(share) else False; ok2 = bool(ltF >= 1.5 * ltK); ok3 = bool(dF <= -0.03)
            R[(k, nm)] = (ok1, ok2, ok3)
            L += [f'\n## {nm}', f'- 筆數 F {len(F)}（{X.F.mean():.1%} 的名額）／K {len(K)}；月數有 F：{F.date.nunique()}',
                  f'- ① 回撤段（{len(eps_of[nm])} 段）F 虧損占比 {share:.0%}（名額占比 {slot:.0%}；門檻 ≥50% 且 ≥1.5×）→ {"✓" if ok1 else "✗"}；F 虧損 {lossF:+.1%}、全部 {lossA:+.1%}（以 1／10 權重累加）',
                  f'- ② 月左尾（≤−15%）F {ltF:.1%} vs K {ltK:.1%}（{ltF / ltK if ltK else np.nan:.1f} 倍；門檻 1.5）→ {"✓" if ok2 else "✗"}',
                  f'- ③ 大盤下跌月（≤−5%，{dn.date.nunique()} 個月）F 平均 {dF:+.1%}（門檻 ≤−3%）、K {dn[~dn.F].r.mean():+.1%} → {"✓" if ok3 else "✗"}',
                  f'- 必報：F 每月平均（扣成本）{F.r.mean():+.2%}（中位 {F.r.median():+.2%}；以月平均序列 {fm.mean():+.2%}，90% 區間 [{ci[0]:+.2%}，{ci[1]:+.2%}]）；K {K.r.mean():+.2%}；右尾（≥+20%）F {(F.r >= 0.2).mean():.1%}／K {(K.r >= 0.2).mean():.1%}',
                  f'- 50 日口徑：F {F.r50.mean():+.2%}（左尾 ≤−20% {(F.r50 <= -0.2).mean():.1%}）／K {K.r50.mean():+.2%}（{(K.r50 <= -0.2).mean():.1%}）']
            for y in (2008, 2011):
                Fy = F[F.yr == y]
                if len(Fy): L.append(f'- {y}：F {len(Fy)} 筆、平均 {Fy.r.mean():+.1%}；K {len(K[K.yr == y])} 筆、平均 {K[K.yr == y].r.mean():+.1%}')
    e, c = '探索：奇數 2005–15', '確認：偶數 2005–2024-11'
    nom = all(R[(0.05, e)]); conf = R[(0.05, c)][0] and R[(0.05, c)][1]
    v = ('探索提名、' + ('確認通過' if conf else '確認不通過')) if nom else f'探索不提名（①②③＝{"".join("✓" if x else "✗" for x in R[(0.05, e)])}）'
    L.insert(1, f'**結論：{v}**\n')
    D.to_pickle(LAB / 'cache/M480_events.pkl')
    return dict(summary='\n'.join(L) + '\n', headline=v, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
