# M-416：X 選股內營收組成（MoM、單月 YoY、集中度）三分位比較。M-417 共用 terciles()。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, M120
from M403 import nw


def setup():
    B = Base(); d = pd.DatetimeIndex(B.dates); fs = full.FullSim(engine.load_spec('x_dh5'), B)
    return B, d, fs


def xsel(B, fs, i):
    U = fs.U; R4 = np.asarray(B.get('R4M'), np.float64) if not hasattr(B, '_r4') else B._r4
    B._r4 = R4; WR = getattr(B, '_wr', None)
    if WR is None: WR = B._wr = np.asarray(B.get('WR50'), np.float64)
    ur = U[i] & np.isfinite(R4[i]); rp = np.full(R4.shape[1], np.nan); rp[ur] = pd.Series(R4[i][ur]).rank(pct=True).to_numpy()
    return (rp > 0.9) & ur & (WR[i] < 20)


def terciles(B, d, fs, facfn, parity, LO, HI, mode='tt'):
    """facfn(i)→每檔因子值；mode tt＝最高 1/3 vs 最低 1/3；te＝最高 1/3 vs 其餘。回傳月度記錄。"""
    T = len(d); sid = np.asarray(B.sid).astype(str); OA = fs.OA; CA = np.asarray(B.get('CAff'), np.float64); U = fs.U
    par = np.array([s[-1].isdigit() and int(s[-1]) % 2 == parity for s in sid])
    rows = []
    for i in sorted(fs.rd):
        if not (pd.Timestamp(LO) <= d[i] <= pd.Timestamp(HI)) or i + 61 >= T: continue
        f = facfn(i); m = xsel(B, fs, i) & par & (OA[i + 1] > 0) & np.isfinite(f); js = np.nonzero(m)[0]
        if len(js) < 6: continue
        X = {}
        for h in (20, 60):
            o = OA[i + 1 + h].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][bad]
            with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
            ok = U[i] & (OA[i + 1] > 0) & np.isfinite(r); x = r - r[ok].mean(); X[h] = x
            if h == 60: p10, p90 = np.percentile(x[ok], [10, 90])
        q = pd.Series(f[js]).rank(pct=True).to_numpy(); hi = q > 2 / 3; lo = (q <= 1 / 3) if mode == 'tt' else ~hi
        rec = dict(t=d[i])
        for g, s in (('hi', hi), ('lo', lo)):
            for h in (20, 60):
                v = X[h][js[s]]; v = v[np.isfinite(v)]; rec[f'{g}{h}'] = v.mean() if len(v) else np.nan
            v = X[60][js[s]]; v = v[np.isfinite(v)]; rec[f'{g}L'] = (v < p10).mean() if len(v) else np.nan; rec[f'{g}R'] = (v > p90).mean() if len(v) else np.nan
            rec[f'n{g}'] = int(s.sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def main(parity=1, LO='2005-02-01', HI='2015-12-31', tag='M-416'):
    B, d, fs = setup(); keys = pd.Index(np.asarray(B.keys).astype(str))
    rv = M120.rev_factors(); R1 = rv['R1 單月年增']; R4w = rv['R4 營收創高']
    import pandas as _pd
    dm = _pd.read_parquet(M120.TWD / 'derived' / 'month_revenue.parquet'); dm = dm[dm.security_key.notna() & dm.security_key.ne('')]
    dm['m'] = dm.period_end.dt.to_period('M')
    W = dm.pivot_table(index='m', columns='security_key', values='revenue', aggfunc='last').astype(float)
    W = W.reindex(pd.period_range(W.index.min(), W.index.max(), freq='M')); W[W <= 0] = np.nan
    C1 = W / W.shift(1) - 1; C3 = W / W.rolling(3, min_periods=3).mean()
    def row(Wd, i):
        p = d[i].to_period('M') - 1
        return Wd.reindex(index=[p], columns=keys).to_numpy(np.float64)[0] if p in Wd.index else np.full(len(keys), np.nan)
    F = {'C1 MoM': C1, 'C2 單月 YoY': R1, 'C3 集中度（上月 ÷ 近三月均）': C3}
    L = [f'# {tag}：X 選股內營收組成（{"奇數" if parity else "偶數"}代碼 {LO[:7]}～{HI[:7]}；超額＝減同日 U 平均）\n',
         '| 因子 | 月數 | 高 1/3 20 日／60 日 | 低 1/3 20 日／60 日 | 差 60 日（t） | 左尾 高／低 | 右尾 高／低 | 與 R4 組內相關 | 提名 |', '|' + '---|' * 9]
    nom = []
    for nm, Wd in F.items():
        D = terciles(B, d, fs, lambda i: row(Wd, i), parity, LO, HI)
        cr = []
        for i in [x for x in sorted(fs.rd) if pd.Timestamp(LO) <= d[x] <= pd.Timestamp(HI)][::3]:
            m = xsel(B, fs, i); a = row(Wd, i)[m]; b = row(R4w, i)[m]; ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() > 5: cr.append(pd.Series(a[ok]).corr(pd.Series(b[ok]), method='spearman'))
        dd = (D.hi60 - D.lo60).dropna(); mm, tt = nw(dd)
        hl, ll = D.hiL.mean(), D.loL.mean(); fav_l = hl if mm > 0 else ll; oth_l = ll if mm > 0 else hl
        ok = abs(mm) >= 0.015 and abs(tt) >= 2 and fav_l - oth_l <= 0.01
        if ok: nom.append(nm)
        L.append(f'| {nm} | {len(D)} | {D.hi20.mean():+.2%}／{D.hi60.mean():+.2%} | {D.lo20.mean():+.2%}／{D.lo60.mean():+.2%} | {mm:+.2%}（{tt:.1f}） | {hl:.1%}／{ll:.1%} | {D.hiR.mean():.1%}／{D.loR.mean():.1%} | {np.nanmean(cr):+.2f} | {"✓" if ok else "—"} |')
    head = ('提名：' + '、'.join(nom)) if nom else '三個因子都不提名'
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
