# M-494：X1 名單剔除「年增驚喜低且公布期漲得少」——偶數確認。判準見 registry_M.md M-494。
import sys, io, contextlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
warnings.filterwarnings('ignore'); CUT = pd.Timestamp('2024-11-24'); pp = lambda x: f'{x * 100:+.2f}'; P1 = lambda x: f'{x * 100:.1f}%'


def pct(v): return pd.Series(np.asarray(v, float)).rank(pct=True, method='average').fillna(.5).to_numpy()


def score(X, dt, SUR, t, j):
    """名單 j 在換股日 t 的（驚喜百分位、公布期漲幅百分位）；公布期起點＝當月 1 日或之前最近交易日收盤。"""
    q = int(dt.searchsorted(pd.Timestamp(dt[t].year, dt[t].month, 1), side='right')) - 1; b = X.Cf[q, j]
    return pct(SUR[t, j]), pct(X.Cf[t, j] / np.where(b > 0, b, np.nan) - 1)


def weak(a, b, c=.5): return (a <= c) & (b <= c) if len(a) >= 4 else np.zeros(len(a), bool)


def setup():
    from data import Base
    import wb, engine, full
    wb.plt = None
    with contextlib.redirect_stdout(io.StringIO()): wb.init(); SUR = np.asarray(wb.f('rev_surprise').a)
    d = wb._d(); B = Base(); assert list(B.keys) == list(d.keys); return d, B, full.FullSim(engine.load_spec('x_dh5'), B), pd.DatetimeIndex(d.dates), SUR, wb


def main():
    d, B, X, dt, SUR, wb = setup(); F50 = wb._fwd(50); T = int(dt.searchsorted(CUT, side='right')); rd = [t for t in X.rd if dt[t] >= pd.Timestamp('2005-01-01')]; nx = dict(zip(X.rd[:-1], X.rd[1:])); rd = [t for t in rd if t in nx and nx[t] + 1 < T]
    def build(sel):
        o = []
        for t in rd:
            j = X.lists(t); j = j[sel[j]]
            if not len(j): continue
            a, b = score(X, dt, SUR, t, j); e = t + 1; u = nx[t] + 1; k = X.V[e, j] & (X.OA[e, j] > 0) & ~X.LU[e, j] & ~X.OS[e, j]; r = np.where(X.OA[u, j] > 0, X.OA[u, j], X.Cf[u, j]) / np.where(X.OA[e, j] > 0, X.OA[e, j], np.nan) - 1 - .0107; r5 = F50[t, j] - .0077 if t + 51 < T else np.full(len(j), np.nan)
            o.append(pd.DataFrame(dict(t=t, y=dt[t].year, j=j, a=a, b=b, r=r, r5=r5, na=~np.isfinite(SUR[t, j]), n=len(j), w40=weak(a, b, .4), w50=weak(a, b, .5), w60=weak(a, b, .6)))[k])
        D = pd.concat(o, ignore_index=True); D['x'] = D.r - D.groupby('t').r.transform('mean'); D['x5'] = D.r5 - D.groupby('t').r5.transform('mean'); return D
    rng = np.random.default_rng(4); W = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(5000)])
    def dif(D, c, h, l):
        y, v = D.y.to_numpy() - 2005, D[c].to_numpy(float); f = lambda m: (np.bincount(y[m & np.isfinite(v)], v[m & np.isfinite(v)], 20), np.bincount(y[m & np.isfinite(v)], minlength=20)); (a, na), (b, nb) = f(h), f(l); z = W @ a / np.maximum(W @ na, 1) - W @ b / np.maximum(W @ nb, 1); g = lambda s: a[s].sum() / max(na[s].sum(), 1) - b[s].sum() / max(nb[s].sum(), 1)
        return g(slice(0, 20)), *np.percentile(z, [5, 95]), g(slice(0, 11)), g(slice(11, 20))
    fm = lambda q: f'{pp(q[0])}（{pp(q[1])}～{pp(q[2])}；{pp(q[3])}／{pp(q[4])}）'
    par = d.parity; SS = {'偶數（確認）': par == 0, '奇數（對照）': par == 1, '全部代碼': np.ones(d.N, bool)}; DD = {k: build(v) for k, v in SS.items()}; out = ['# M-494：X1 名單剔除「驚喜低且公布期漲少」\n', '']; J = None
    out += ['## 留下 − 剔除（同月去均值，點；括號＝90% 區間；2005–15／2016–24）', '| 樣本 | 門檻 | 筆數（剔除占比、每月檔數） | 到下次換股 | 50 日 | 50 日左尾 名單→留下（剔除者） | 50 日右尾 名單→留下（剔除者） |', '|---|---|---|---|---|---|---|']
    for k, D in DD.items():
        for c in ('w50', 'w40', 'w60'):
            w = D[c].to_numpy(); a, b = dif(D, 'x', ~w, w), dif(D, 'x5', ~w, w); q = D.r5.notna().to_numpy(); lt = [(D.r5[m & q] <= -.2).mean() for m in (np.ones(len(D), bool), ~w, w)]; rt = [(D.r5[m & q] >= .3).mean() for m in (np.ones(len(D), bool), ~w, w)]
            out.append(f'| {k} | {c[1:]}% | {len(D)}（{w.mean():.0%}、{w.sum() / D.t.nunique():.1f}／{len(D) / D.t.nunique():.1f}） | {fm(a)} | {fm(b)} | {P1(lt[0])}→{P1(lt[1])}（{P1(lt[2])}） | {P1(rt[0])}→{P1(rt[1])}（{P1(rt[2])}） |')
            if J is None:
                gid = D.t.to_numpy(); kk = D.groupby('t').w50.transform('sum').to_numpy(); g2 = np.random.default_rng(494); rv = D.r.to_numpy(); base = rv[~w].mean(); Z = []
                for _ in range(1000): o_ = np.lexsort((g2.random(len(D)), gid)); rk = np.empty(len(D), int); rk[o_] = pd.Series(gid[o_]).groupby(gid[o_]).cumcount().to_numpy(); Z.append(rv[rk >= kk].mean())
                pc = float((np.array(Z) < base).mean()); dl, dr = lt[1] - lt[0], rt[1] - rt[0]; J = [a[0] >= .01 and min(a[3:]) > 0 and a[1] > 0, b[0] > 0 and min(b[3:]) > 0, dl <= .005 and dr >= 0 and dr >= 2 * max(dl, 0), pc >= .95]; hd = (a, b, dl, dr, pc, base, np.mean(Z))
    D = DD['偶數（確認）']; w = D.w50.to_numpy(); out += [f'\n## 偶數必報\n- 隨機剔除同檔數：留下者到換股平均 {pp(hd[5])}%，隨機平均 {pp(hd[6])}%，百分位 {hd[4]:.1%}']
    for nm, m in (('驚喜高・漲多', (D.a > .5) & (D.b > .5)), ('驚喜高・漲少', (D.a > .5) & (D.b <= .5)), ('驚喜低・漲多', (D.a <= .5) & (D.b > .5)), ('驚喜低・漲少', (D.a <= .5) & (D.b <= .5))): q = D[m]; out.append(f'- {nm}：{len(q)} 筆，到換股去均值 {pp(q.x.mean())}（{pp(q.x[q.y <= 2015].mean())}／{pp(q.x[q.y > 2015].mean())}）、50 日 {pp(q.x5.mean())}；淨報酬 {pp(q.r.mean())}%、中位 {pp(q.r.median())}%；50 日左尾 {P1((q.r5.dropna() <= -.2).mean())}、右尾 {P1((q.r5.dropna() >= .3).mean())}')
    e = ~D.y.isin((2013, 2014)).to_numpy(); c1 = (D.r < D.r.quantile(.99)).to_numpy(); out += [f'- 排除 2013～2014：{fm(dif(D, "x", ~w & e, w & e))}；去掉最高 1%：{fm(dif(D, "x", ~w & c1, w & c1))}；驚喜缺值 {D.na.mean():.1%}', '- 逐年（到換股，留下 − 剔除）：' + '、'.join(f'{y} {pp(D.x[~w & (D.y == y)].mean() - D.x[w & (D.y == y)].mean())}' for y in range(2005, 2025))]
    ck = lambda z: '✓' if z else '✗'; ok = all(J); out[1] = f'**{"四項全過 → 可執行 L-308" if ok else "不通過、結案（L-308 不執行）"}**\n\n' + '\n'.join(f'- 判準 {i + 1} {n}：{ck(v)}' for i, (n, v) in enumerate(zip((f'到換股 ≥ +1.0 點、兩期皆正、90% 下緣 > 0（{fm(hd[0])}）', f'50 日兩期皆正（{fm(hd[1])}）', f'左尾增 {pp(hd[2])} ≤ 0.5 點、右尾增 {pp(hd[3])} ≥ 2 倍', f'勝過隨機剔除 95%（{hd[4]:.1%}）'), J))) + '\n'
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'{"通過" if ok else "不通過"} {"".join(map(ck, J))}：偶數 留下 − 剔除 到換股 {pp(hd[0][0])}（{pp(hd[0][3])}／{pp(hd[0][4])}）、50 日 {pp(hd[1][0])}')


if __name__ == '__main__': print(main()['summary'])
