# M-292：月營收標準化驚喜（SUR1、SUR3）取代或補強 R4（探索奇數、確認偶數 2005–15；2016–24 一致性）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M272 import Ctx, block_p
import M120

LT, RT = -0.15, 0.20


def sur():
    d = pd.read_parquet(M120.TWD / 'derived' / 'month_revenue.parquet'); d = d[d.security_key.notna() & d.security_key.ne('')]
    d['m'] = pd.to_datetime(d.period_end).dt.to_period('M')
    W = d.pivot_table(index='m', columns='security_key', values='revenue', aggfunc='last').astype(float)
    W = W.reindex(pd.period_range(W.index.min(), W.index.max(), freq='M')); W[W <= 0] = np.nan
    out = {}
    for nm, X in (('SUR1', W), ('SUR3', W.rolling(3, min_periods=3).sum())):
        D = X - X.shift(12); mu = D.shift(1).rolling(12, min_periods=10).mean(); sd = D.shift(1).rolling(12, min_periods=10).std()
        with np.errstate(all='ignore'): out[nm] = ((D - mu) / sd.where(sd > 0)).replace([np.inf, -np.inf], np.nan)
    return out


def main():
    C = Ctx(); S, B = C.S, C.B; d = pd.DatetimeIndex(C.d); keys = np.asarray(B.keys).astype(str)
    SU = sur(); rows = []; ic = []
    for k, t in enumerate(C.rd):
        if t + 1 >= S.TEND or k + 1 >= len(C.rd) or C.rd[k + 1] + 1 >= S.TEND or not (2005 <= d[t].year <= 2024): continue
        ok = S.V[t + 1] & (S.OA[t + 1] > 0); m = d[t].to_period('M') - 1
        w = S.W[t]; wsel = lambda idx: idx[np.isfinite(w[idx]) & (w[idx] < 20)]
        R4p = S.cands(t, 'P0'); R4p = R4p[ok[R4p]]
        if len(R4p) == 0: continue
        sets = {'R4 前 10%': R4p, 'X：R4 ∩ W': wsel(R4p)}
        vals = {}
        for nm in ('SUR1', 'SUR3'):
            if m not in SU[nm].index: continue
            v = SU[nm].loc[m].reindex(keys).to_numpy(float); vals[nm] = v
            jj = np.nonzero(np.asarray(S.U[t], bool) & np.isfinite(v))[0]
            if len(jj) <= 50: continue
            top = jj[v[jj] >= np.quantile(v[jj], 0.9)]; top = top[ok[top]]
            sets[f'{nm} 前 10%'] = top; sets[f'{nm} ∩ W'] = wsel(top)
        allidx = np.unique(np.concatenate(list(sets.values())))
        with np.errstate(all='ignore'): rr = C.exit_px(k + 1, allidx) / S.OA[t + 1, allidx] - 1
        R = dict(zip(allidx, rr))
        for nm, idx in sets.items():
            for odd in (True, False):
                z = [R[j] for j in idx if C.odd[j] == odd and np.isfinite(R[j])]
                xr = [R[j] for j in sets['X：R4 ∩ W'] if C.odd[j] == odd]
                rows.append(dict(t=d[t], v=nm, odd=odd, r=np.mean(z) if z else 0.0, n=len(z), rs=np.array(z),
                                 ov=(len(set(idx) & set(sets['X：R4 ∩ W' if '∩' in nm else 'R4 前 10%'])) / max(len(idx), 1))))
        pr = np.array([R[j] for j in R4p]); 
        for nm, v in vals.items():
            for odd in (True, False):
                mk = (C.odd[R4p] == odd) & np.isfinite(v[R4p]) & np.isfinite(pr)
                if mk.sum() < 10: continue
                a, b = v[R4p][mk], pr[mk] - pr[mk].mean(); ic.append(dict(t=d[t], v=nm, odd=odd, ic=pd.Series(a).rank().corr(pd.Series(b).rank()),
                    lthi=np.mean(b[a >= np.quantile(a, 2 / 3)] + pr[mk].mean() < LT), ltlo=np.mean(b[a <= np.quantile(a, 1 / 3)] + pr[mk].mean() < LT),
                    hi=np.mean(b[a >= np.quantile(a, 2 / 3)]), lo=np.mean(b[a <= np.quantile(a, 1 / 3)])))
    D = pd.DataFrame(rows); I = pd.DataFrame(ic)
    samp = {'探索：奇數 2005–15': (True, 2005, 2015), '確認：偶數 2005–15': (False, 2005, 2015), '一致性：2016–24（奇數＋偶數分別平均）': (None, 2016, 2024)}
    L = ['# M-292：月營收標準化驚喜（SUR）取代或補強 R4\n']; res = {}
    for sn, (odd, y0, y1) in samp.items():
        q = D[(D.t.dt.year >= y0) & (D.t.dt.year <= y1)]; qi = I[(I.t.dt.year >= y0) & (I.t.dt.year <= y1)]
        if odd is not None: q = q[q.odd == odd]; qi = qi[qi.odd == odd]
        L.append(f'\n## {sn}\n')
        L.append('| 名單 | 每月平均 | 差 vs 對照 | P | 左尾率 | 右尾率 | 平均檔數 | 與對照重疊 |'); L.append('|---|---|---|---|---|---|---|---|')
        P = q.groupby(['t', 'v']).r.mean().unstack()
        for v in ['R4 前 10%', 'SUR1 前 10%', 'SUR3 前 10%', 'X：R4 ∩ W', 'SUR1 ∩ W', 'SUR3 ∩ W']:
            if v not in P: continue
            ref = 'X：R4 ∩ W' if '∩' in v else 'R4 前 10%'
            z = q[q.v == v]; rs = np.concatenate([x for x in z.rs if len(x)]) if len(z) else np.array([])
            dv = (P[v] - P[ref]).dropna(); pv = block_p(dv.values) if v != ref else np.nan
            res[(sn, v)] = dict(d=dv.mean(), p=pv, lt=(rs < LT).mean(), rt=(rs > RT).mean())
            L.append(f"| {v} | {P[v].mean():+.2%} | {'' if v == ref else f'{dv.mean()*100:+.2f}pt'} | {'' if v == ref else f'{pv:.2f}'} | {(rs < LT).mean():.1%} | {(rs > RT).mean():.1%} | {z.n.mean():.1f} | {'' if v == ref else f'{z.ov.mean():.0%}'} |")
        for nm in ('SUR1', 'SUR3'):
            g = qi[qi.v == nm].groupby('t').agg(ic=('ic', 'mean'), lthi=('lthi', 'mean'), ltlo=('ltlo', 'mean'), hi=('hi', 'mean'), lo=('lo', 'mean'))
            tt = g.ic.mean() / g.ic.std() * np.sqrt(len(g))
            res[(sn, nm + ' 補強')] = dict(ic=g.ic.mean(), t=tt, lthi=g.lthi.mean(), ltlo=g.ltlo.mean())
            L.append(f"\n- R4 池內 {nm} 補強：IC {g.ic.mean():+.3f}（t {tt:+.1f}）；最高／最低三分組超額 {g.hi.mean()*100:+.2f}／{g.lo.mean()*100:+.2f}pt，左尾 {g.lthi.mean():.1%}／{g.ltlo.mean():.1%}")
    E, Cf = '探索：奇數 2005–15', '確認：偶數 2005–15'; nom, conf = [], []
    for v in ('SUR1 ∩ W', 'SUR3 ∩ W'):
        e = res.get((E, v)); x = res.get((E, 'X：R4 ∩ W'))
        if e and e['d'] >= 0.003 and e['p'] >= 0.8 and e['lt'] <= x['lt'] and e['rt'] >= x['rt'] - 0.02:
            nom.append(v); f = res.get((Cf, v))
            if f and f['d'] >= 0.0015 and f['p'] >= 0.7: conf.append(v)
    for nm in ('SUR1 補強', 'SUR3 補強'):
        e = res.get((E, nm))
        if e and e['ic'] > 0 and e['t'] >= 2 and e['lthi'] <= e['ltlo']:
            nom.append(nm); f = res.get((Cf, nm))
            if f and f['ic'] > 0 and f['t'] >= 1.5: conf.append(nm)
    head = f"探索提名 {'、'.join(nom) if nom else '無'}；確認通過 {'、'.join(conf) if conf else '無'}"
    L.insert(1, f'**結論：{head}**\n')
    L.append('\n註：各樣本只用該半代碼的股票（名單以全部代碼決定，再取該半）；2016–24 為奇偶兩半的每月平均再平均。')
    return dict(summary='\n'.join(L) + '\n', headline=head)


if __name__ == '__main__':
    print(main()['summary'])
