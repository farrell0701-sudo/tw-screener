# M-498：SP＋離高 ≤5% 名單內，用「單月年增＋毛利率增幅」排序取前一半——偶數確認；定義見 registry_M.md
# 測試用：M498_ODD=1 時只跑奇數（登記前除錯，不碰偶數）
import os
from pathlib import Path


def main():
    nd = Path(__file__).resolve().parents[1] / 'workbench' / 'notes'; G = {'__file__': str(nd / 'rev_sp_decompose.py'), '__name__': 'm498'}; s = (nd / 'rev_sp_decompose.py').read_text(encoding='utf-8'); exec(s[:s.index('def res(a, b)')], G)
    np, pd, X, U, DH, T, dt, op, rk = (G[k] for k in ('np', 'pd', 'X', 'U', 'DH', 'T', 'dt', 'op', 'rk')); A2, allm, y1, S12, LS, GP, GPq, FT, dls, qi, f_, d, Qn = (G[k] for k in ('A2', 'allm', 'y1', 'S12', 'LS', 'GP', 'GPq', 'FT', 'dls', 'qi', 'f_', 'd', 'Qn'))
    S_ = FT['年增驚喜']; AMT, ATR = f_('amt', n=20), f_('atrp', n=20); RVq = Qn('Revenue'); GM = GPq / np.where(RVq > 0, RVq, np.nan); par = np.asarray(d.parity); rd = np.asarray(X.rd); rng = np.random.default_rng(498); LT, RT_ = {50: -.2, 250: -.3}, {50: .2, 250: .5}

    def build(sel, near=.05, worst=False):
        o = []
        for i in allm:
            a = A2[i]; yr = dt[a].year
            if yr < 2007 or yr in (2013, 2014) or a + 51 >= T: continue
            j = np.nonzero(U[a] & sel & np.isfinite(y1[i]))[0]; k = max([x for x in range(len(qi)) if dls[x] <= dt[a]], default=-1); nn = np.full(len(j), np.nan); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else nn; val = rk(rk(LS[i, j]) + gp); su = rk(S_[i, j]); b = X.V[a + 1, j] & (X.OA[a + 1, j] > 0) & ~X.LU[a + 1, j] & ~X.OS[a + 1, j]
            sp = (su > .67) & ((val > .67) | (worst & ~np.isfinite(mv))); u = np.searchsorted(rd, a); xl = set(np.asarray(X.lists(rd[u])).tolist()) if u < len(rd) else set()
            D = dict(t=a, y=yr, j=j, F1=y1[i, j], F2=GM[k, j] - GM[k - 4, j] if k >= 4 else nn, amt=AMT[a, j] / 1e8, atr=ATR[a, j], x1=[v in xl for v in j], keep=sp & (DH[a, j] >= -near) & b)
            for h in (50, 250): z = op(a + 1 + h, j) / op(a + 1, j) - 1 if a + 1 + h < T else nn; z = np.where(b, z, np.nan); D[f'r{h}'] = z; D[f'e{h}'] = z - np.nanmean(z) if np.isfinite(z).any() else z
            o.append(pd.DataFrame(D)[lambda z: z.keep])
        D = pd.concat(o, ignore_index=True); pc = lambda c: D.groupby('t')[c].rank(pct=True).fillna(.5); D['c2'] = (pc('F1') + pc('F2')) / 2; return D

    def pick(D, h=50, fr=.5, top=None, mn=6):  # 每月依 c2 由高到低取前 fr（無條件進位）或前 top 檔
        o = {}
        for t, q in D.groupby('t'):
            q = q.dropna(subset=[f'e{h}'])
            if len(q) < mn: continue
            n = min(top, len(q)) if top else int(np.ceil(len(q) * fr - 1e-9)); q = q.sort_values('c2', ascending=False, kind='stable'); u, w = q.iloc[:n], q.iloc[n:]; r = f'r{h}'; o[t] = (u[f'e{h}'].mean(), q[f'e{h}'].mean(), w[f'e{h}'].mean(), n, len(q), (u[r] <= LT[h]).sum(), (q[r] <= LT[h]).sum(), (u[r] >= RT_[h]).sum(), (q[r] >= RT_[h]).sum(), u.amt.median(), q.amt.median(), u.atr.mean(), q.atr.mean(), u.x1.mean(), q.x1.mean(), u[r].mean(), q[r].mean())
        return pd.DataFrame(o, index=['a', 'm', 'b', 'n', 'N', 'tl', 'tm', 'ra', 'rm', 'amt', 'amtm', 'atr', 'atrm', 'x1', 'x1m', 'ru', 'rq']).T
    yo = lambda v: dt[v.index].year; P = lambda v: f'{v * 100:+.1f}'

    def bs(v): z = pd.DataFrame(dict(v=v.to_numpy(float), y=yo(v))).dropna(); M = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([M[ix].sum(0) for ix in rng.integers(0, len(M), (4000, len(M)))]); w = w[:, 0] / w[:, 1]; return z.v.mean(), *np.percentile(w, [5, 95]), z.v[z.y <= 2015].mean(), z.v[z.y > 2015].mean()
    fm = lambda b: f'{P(b[0])}（{P(b[1])}～{P(b[2])}；{P(b[3])}／{P(b[4])}）'; ck = lambda z: '✓' if z else '✗'
    yrs = lambda v: v.groupby(yo(v)).agg(['mean', 'size']); cnt = lambda v: (lambda g: ((g['mean'] > 0).sum(), len(g)))(yrs(v)[lambda g: g['size'] >= 4])
    SS = {'奇數（探索）': par == 1} if os.environ.get('M498_ODD') else {'偶數（確認）': par == 0, '奇數（探索）': par == 1}; out = ['# M-498：SP＋離高 ≤5% 名單內排序——偶數確認\n', '', '## 前一半 vs 整份名單（點；括號＝90% 區間；2007–15／2016–24）', '| 樣本 | 月數 | 每月檔數 | 整份名單贏股池 50 日 | 前一半 − 整份 50 日 | 贏的年度 | 前一半 − 後一半 50 日 | 50 日大跌 前一半／整份 | 50 日大漲 前一半／整份 | 前一半 − 整份 250 日 |', '|---|---|---|---|---|---|---|---|---|---|']; res = {}
    for k, sel in SS.items(): D = build(sel); A, B = pick(D), pick(D, 250); v = A.a - A.m; b, c = bs(v), cnt(v); tl = (A.tl.sum() / A.n.sum(), A.tm.sum() / A.N.sum()); res[k] = (D, A, B, v, b, c, tl); out.append(f'| {k} | {len(A)} | {A.N.mean():.1f} | {fm(bs(A.m))} | **{fm(b)}** | {c[0]}／{c[1]}（{c[0] / c[1]:.0%}） | {fm(bs(A.a - A.b))} | {tl[0]:.1%}／{tl[1]:.1%} | {A.ra.sum() / A.n.sum():.1%}／{A.rm.sum() / A.N.sum():.1%} | {fm(bs(B.a - B.m))} |')
    k0 = next(iter(SS)); sel = SS[k0]; D, A, B, v, b, c, tl = res[k0]; J1 = b[0] > 0 and b[1] > 0 and min(b[3:]) > 0; J2 = c[0] / c[1] >= .8; J3 = tl[0] <= tl[1] + .01; pl = []; out += [f'\n## 鄰近設定（{k0}，前段 − 整份 50 日）']
    for n, E, kw in (('取前 1/3', D, dict(fr=1 / 3)), ('取前 2/3', D, dict(fr=2 / 3)), ('離高 ≤3%', build(sel, .03), {}), ('離高 ≤8%', build(sel, .08), {})): Z = pick(E, **kw); z = Z.a - Z.m; zb = bs(z); pl.append(min(zb[3:]) > 0); out.append(f'- {n}（{len(Z)} 個月、每月 {Z.N.mean():.0f} 檔取 {Z.n.mean():.0f}）：{fm(zb)}，贏 {cnt(z)[0]}／{cnt(z)[1]} 年 {ck(pl[-1])}')
    J4 = all(pl); W = pick(build(sel, worst=True)); w = W.a - W.m; cap = D[D.e50 < D.e50.quantile(.99)]; C = pick(cap); cv = C.a - C.m; r_ = {}; out += [f'\n## 必報（{k0}）', '- 逐年（前一半 − 整份，50 日）：' + '、'.join(f'{y}:{P(x)}({n}月)' for y, x, n in yrs(v).itertuples()), f'- 缺市值者全列入：{fm(bs(w))}；去掉最高 1%：{fm(bs(cv))}', f'- 前一半／整份：成交額中位（億）{A.amt.median():.2f}／{A.amtm.median():.2f}、ATR% {A.atr.mean():.1%}／{A.atrm.mean():.1%}、在 X1 名單 {A.x1.mean():.0%}／{A.x1m.mean():.0%}', f'- 扣 1.07% 後 50 日絕對：前一半 {P(A.ru.mean() - .0107)}%、整份 {P(A.rq.mean() - .0107)}%；逐月報酬÷標準差 {A.ru.mean() / A.ru.std():.2f}／{A.rq.mean() / A.rq.std():.2f}']
    for f, n in (('F1', '單月年增'), ('F2', '毛利率增幅')): E = D.copy(); E['c2'] = E.groupby('t')[f].rank(pct=True).fillna(.5); Z = pick(E); z = Z.a - Z.m; out.append(f'- 只用{n}：{fm(bs(z))}，贏 {cnt(z)[0]}／{cnt(z)[1]} 年')
    if not os.environ.get('M498_ODD'):
        E = build(np.ones(len(par), bool)); Z, Z2 = pick(E, top=10, mn=11), pick(E, 250, top=10, mn=11); z = Z.a - Z.m; n_ = E.groupby('t').size(); out += ['\n## 全部代碼、實際用法（名單 >10 檔才排，取前 10；含奇數，不列判準）', f'- 每月 {n_.mean():.0f} 檔、>10 檔的月份 {(n_ > 10).mean():.0%}（{len(Z)} 個月）：前 10 − 整份 50 日 {fm(bs(z))}，贏 {cnt(z)[0]}／{cnt(z)[1]} 年；250 日 {fm(bs(Z2.a - Z2.m))}；50 日大跌 {Z.tl.sum() / Z.n.sum():.1%}／{Z.tm.sum() / Z.N.sum():.1%}；報酬÷標準差 {Z.ru.mean() / Z.ru.std():.2f}／{Z.rq.mean() / Z.rq.std():.2f}；成交額中位 {Z.amt.median():.2f}／{Z.amtm.median():.2f} 億']
    J = (J1, J2, J3, J4); ok = all(J); out[1] = f'**{"通過" if ok else "不通過"}**\n\n' + '\n'.join(f'- 判準 {i} {n}：{ck(x)}' for i, (n, x) in enumerate(zip(('平均與兩期', '8 成年度', '大跌不增加', '鄰近設定'), J), 1)) + '\n'
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'SP＋離高≤5% 名單內排序 {"通過" if ok else "不通過"} {"".join(map(ck, J))}：{k0} 前一半 − 整份 50 日 {fm(b)}、贏 {c[0]}／{c[1]} 年')


if __name__ == '__main__': print(main()['summary'])
