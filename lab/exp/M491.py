# M-491：X1 主候選名單內年增驚喜（R5）上半 vs 下半，偶數確認。判準見 registry_M.md M-491。
import sys, io, contextlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
warnings.filterwarnings('ignore'); COST = .0077; pp = lambda x: f'{x * 100:+.2f}'; P1 = lambda x: f'{x * 100:.1f}%'


def main():
    from data import Base
    import wb, engine, full
    wb.plt = None
    with contextlib.redirect_stdout(io.StringIO()): wb.init(); atr = wb.f('atrp', n=20).a
    d = wb._d(); B = Base(); assert list(B.keys) == list(d.keys); dates = pd.DatetimeIndex(d.dates); X = full.FullSim(engine.load_spec('x_dh5'), B)
    rd = [t for t in X.rd if pd.Timestamp('2005-01-01') <= dates[t] <= pd.Timestamp('2024-08-31')]; nxt = {t: X.rd[X.rd.index(t) + 1] for t in rd}; assert max(max(t + 51, nxt[t] + 1) for t in rd) < dates.searchsorted(pd.Timestamp('2024-11-25'))
    F50 = wb._fwd(50); W = wb._rev_monthly(); r1 = W / W.shift(12) - 1; S = {}
    for n in (12, 24): m = r1.shift(1).rolling(n, min_periods=int(np.ceil(n * 10 / 12))); sd = m.std(); S[n] = wb._rev_daily((r1 - m.mean()) / sd.where(sd > 0))
    R4, DH = np.asarray(B.get('R4M'), float), np.asarray(B.get('DHC250'), float); rows = []
    for t in rd:
        j = X.lists(t); j = j[np.isfinite(F50[t, j]) & np.isfinite(S[12][t, j])]
        if len(j): rows.append(pd.DataFrame({'t': t, 'par': d.parity[j], 'r50': F50[t, j] - COST, 'rm': d.Ofill[nxt[t] + 1, j] / d.O[t + 1, j] - 1 - COST, 's12': S[12][t, j], 's24': S[24][t, j], 'R4': R4[t, j], 'DH': DH[t, j], 'ATR': atr[t, j]}))
    A = pd.concat(rows, ignore_index=True); A['yr'] = dates[A.t].year; ys = np.arange(2005, 2025); rng = np.random.default_rng(4); WT = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(2000)])
    def prep(D): D = D[D.groupby('t').t.transform('size') >= 5].copy(); [D.__setitem__('x' + k, D[k] - D.groupby('t')[k].transform('mean')) for k in ('r50', 'rm')]; return D
    def diff(D, c, h, l, q=(5, 95)):
        y, v = D.yr.to_numpy() - 2005, D[c].to_numpy(float); f = lambda m: (np.bincount(y[m & np.isfinite(v)], v[m & np.isfinite(v)], 20), np.bincount(y[m & np.isfinite(v)], minlength=20)); (a, na), (b, nb) = f(h), f(l)
        z = WT @ a / np.maximum(WT @ na, 1) - WT @ b / np.maximum(WT @ nb, 1); return a.sum() / na.sum() - b.sum() / nb.sum(), *np.percentile(z, q), *(a[k].sum() / na[k].sum() - b[k].sum() / nb[k].sum() for k in (slice(0, 11), slice(11, 20)))
    out = ['# M-491：X1 主候選名單內，年增驚喜上半 vs 下半（偶數確認）\n', '@@']; T = []; J = None; keep = {}
    for nm, D in (('偶數（確認）', A[A.par == 0]), ('奇數（對照）', A[A.par == 1]), ('全部代碼（只報告）', A)):
        D = prep(D); keep[nm] = D
        for s, cut, lab in (('s12', .5, '12 月・1/2'), ('s12', 1 / 3, '12 月・1/3'), ('s24', .5, '24 月・1/2')):
            p = D.groupby('t')[s].rank(pct=True).to_numpy(); h, l = p > 1 - cut, p <= cut; a, b = diff(D, 'xr50', h, l), diff(D, 'xrm', h, l); lt = [(D.r50[m] <= -.2).mean() for m in (h, l)]; rt = [(D.r50[m] >= .3).mean() for m in (h, l)]
            T.append({'樣本': nm, '分法': lab, '筆數': len(D), '月數': D.t.nunique(), '50日差': pp(a[0]), '90%區間': f'{pp(a[1])}～{pp(a[2])}', '兩期': f'{pp(a[3])}／{pp(a[4])}', '到換股差': pp(b[0]), '換股90%': f'{pp(b[1])}～{pp(b[2])}', '換股兩期': f'{pp(b[3])}／{pp(b[4])}', '左尾 高/低': f'{P1(lt[0])}／{P1(lt[1])}', '右尾 高/低': f'{P1(rt[0])}／{P1(rt[1])}', '淨 高/低': f'{pp(D.r50[h].mean())}／{pp(D.r50[l].mean())}'})
            if J is None: dl, dr = lt[0] - lt[1], rt[0] - rt[1]; J = [a[0] >= .015 and a[1] > 0, min(a[3:]) > 0, dl <= .02 and dr >= 2 * max(dl, 0) and dr > 0, b[0] > 0 and min(b[3:]) > 0]; hd = (a, b)
    out += [pd.DataFrame(T).to_markdown(index=False)]
    D = keep['偶數（確認）']; p = D.groupby('t').s12.rank(pct=True).to_numpy(); h, l = p > .5, p <= .5; k = ~D.yr.isin((2013, 2014)).to_numpy(); c = (D.r50 < D.r50.quantile(.99)).to_numpy()
    out += ['\n## 偶數必報', f'- 排除 2013～2014：{pp(diff(D, "xr50", h & k, l & k)[0])}；去掉最高 1%：{pp(diff(D, "xr50", h & c, l & c)[0])}；中位數差 {pp(D.r50[h].median() - D.r50[l].median())}', '- 逐年（50 日）：' + '、'.join(f'{y} {pp(D.xr50[h & (D.yr == y)].mean() - D.xr50[l & (D.yr == y)].mean())}' for y in ys if (h & (D.yr == y)).sum() >= 5)]
    Z = pd.concat([D.groupby('t')[q].rank(pct=True) for q in ('s12', 'R4', 'DH', 'ATR')], axis=1); Z = (Z - Z.groupby(D.t).transform('mean')).fillna(0).to_numpy(); yv = D.xr50.to_numpy(); yy = D.yr.to_numpy() - 2005; XX = np.array([Z[yy == i].T @ Z[yy == i] for i in range(20)]); XY = np.array([Z[yy == i].T @ yv[yy == i] for i in range(20)])
    b0 = np.linalg.solve(XX.sum(0), XY.sum(0)); bs = np.array([np.linalg.solve(np.tensordot(w, XX, 1), w @ XY) for w in WT]); q = np.percentile(bs, [5, 95], axis=0); out += ['- 同時控制（最低→最高百分位，50 日點，90%）：' + '；'.join(f'{n} {pp(b0[i])}（{pp(q[0, i])}～{pp(q[1, i])}）' for i, n in enumerate(('年增驚喜', 'R4', '距高', 'ATR%')))]
    D = keep['全部代碼（只報告）']; h = (D.groupby('t').s12.rank(pct=True) > .5).to_numpy(); g = D[h].groupby('t'); a, b = g.rm.mean(), D.groupby('t').rm.mean(); out += [f'- 全部代碼、到換股每月平均：上半 {pp(a.mean())} vs 整張名單 {pp(b.mean())}（每月標準差 {a.std() * 100:.1f} vs {b.std() * 100:.1f}；每月檔數 {g.size().mean():.0f} vs {len(D) / D.t.nunique():.0f}）']
    ok = lambda z: '✓' if z else '✗'; out[1] = '\n'.join(f'- 判準 {i + 1} {n}：{ok(v)}' for i, (n, v) in enumerate(zip(('50 日差 ≥ 1.5 點且 90% 下限 > 0', '兩期皆正', '左右尾', '到下次換股兩期皆正'), J))) + f'\n\n**{"通過" if all(J) else "不通過"}**\n'
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'{"通過" if all(J) else "不通過"} {"".join(ok(v) for v in J)}：50 日差 {pp(hd[0][0])}（{pp(hd[0][3])}／{pp(hd[0][4])}）、到換股 {pp(hd[1][0])}')


if __name__ == '__main__': print(main()['summary'])
