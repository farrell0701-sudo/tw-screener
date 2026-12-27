# M-497：SP 股（驚喜＋便宜）加趨勢濾網（T_ld>0、離高 ≤5%、兩者都有）——偶數確認；定義見 registry_M.md
from pathlib import Path


def main():
    nd = Path(__file__).resolve().parents[1] / 'workbench' / 'notes'; G = {'__file__': str(nd / 'rev_sp_decompose.py'), '__name__': 'm497'}; s = (nd / 'rev_sp_decompose.py').read_text(encoding='utf-8'); exec(s[:s.index('def res(a, b)')], G)
    np, pd, X, U, DH, Cf, T, dt, op, rk = (G[k] for k in ('np', 'pd', 'X', 'U', 'DH', 'Cf', 'T', 'dt', 'op', 'rk')); allm, A2, y1, S12, LS, GP, FT, dls, qi, f_, d = (G[k] for k in ('allm', 'A2', 'y1', 'S12', 'LS', 'GP', 'FT', 'dls', 'qi', 'f_', 'd')); S_ = FT['年增驚喜']; TL, AMT = f_('tld'), f_('amt', n=20); par = np.asarray(d.parity); rd = np.asarray(X.rd); px = np.asarray(d.taiex, float); bull = px > pd.Series(px).rolling(200).mean().to_numpy(); rng = np.random.default_rng(497); HS = (50, 250); LT = {50: -.2, 250: -.3}

    def build(sel, q=.67, worst=False):
        o, xr = [], []
        for i in allm:
            a = A2[i]; yr = dt[a].year
            if yr < 2007 or yr in (2013, 2014) or a + 51 >= T: continue
            j = np.nonzero(U[a] & sel & np.isfinite(y1[i]))[0]; k = max([x for x in range(len(qi)) if dls[x] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); r1 = rk(rk(LS[i, j]) + gp); su = rk(S_[i, j]) > q; sp = su & ((r1 > q) | (worst & ~np.isfinite(mv)))
            b = X.V[a + 1, j] & (X.OA[a + 1, j] > 0) & ~X.LU[a + 1, j] & ~X.OS[a + 1, j]; D = dict(t=a, y=yr, j=j, sp=sp, L=TL[a, j] > 0, H=DH[a, j] >= -.05, amt=AMT[a, j] / 1e8, bull=bull[a - 1], b=b)
            for h in HS:
                z = op(a + 1 + h, j) / op(a + 1, j) - 1 if a + 1 + h < T else np.full(len(j), np.nan); z = np.where(b, z, np.nan); D[f'r{h}'] = z; D[f'e{h}'] = z - np.nanmean(z) if np.isfinite(z).any() else z
            nx_ = A2.get(i + 1); m = op(nx_ + 1, j) / op(a + 1, j) - 1 if nx_ and nx_ + 1 < T else np.full(len(j), np.nan); D['m'] = np.where(b, m, np.nan); u = np.searchsorted(rd, a); xl = set(np.asarray(X.lists(rd[u])).tolist()) if u < len(rd) else set(); D['x1'] = [v in xl for v in j]; o.append(pd.DataFrame(D)[lambda z: z.b])
        return pd.concat(o, ignore_index=True)

    def bs(v, y):
        z = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); M = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([M[ix].sum(0) for ix in rng.integers(0, len(M), (4000, len(M)))]); w = w[:, 0] / w[:, 1]; return z.v.mean(), *np.percentile(w, [5, 95]), z.v[z.y <= 2015].mean(), z.v[z.y > 2015].mean()
    P = lambda v: f'{v * 100:+.1f}'; fm = lambda b: f'{P(b[0])}（{P(b[1])}～{P(b[2])}；{P(b[3])}／{P(b[4])}）'; mm = lambda D, m, c: D[m].groupby('t')[c].mean(); yo = lambda v: dt[v.index].year
    lev = lambda D, m, c: bs((v := mm(D, m, c).dropna()), yo(v)); dif = lambda D, a, b, c: bs((v := (mm(D, a, c) - mm(D, b, c)).dropna()), yo(v)); tail = lambda D, m, h: (D[f'r{h}'][m] <= LT[h]).sum() / D[f'r{h}'][m].notna().sum(); pos = lambda b: b[0] > 0 and b[1] > 0 and min(b[3:]) > 0
    arms = lambda D: {'A SP 全部': D.sp, 'B ＋T_ld>0': D.sp & D.L, 'C ＋離高≤5%': D.sp & D.H, 'D 兩者都有': D.sp & D.L & D.H, '只有 T_ld>0（離高>5%）': D.sp & D.L & ~D.H, '只有離高≤5%（T_ld≤0）': D.sp & ~D.L & D.H, '兩者都沒有': D.sp & ~D.L & ~D.H}
    SS = {'偶數（確認）': par == 0, '奇數（探索）': par == 1, '全部代碼': np.ones(len(par), bool)}; DD = {k: build(v) for k, v in SS.items()}; out = ['# M-497：SP 股加趨勢濾網——偶數確認\n', '']
    out += ['## 各組贏股池（點；括號＝90% 區間；2007–15／2016–24）', '| 樣本 | 組 | 每月檔數 | 50 日 | 250 日 | 50 日絕對（扣 1.07%） | 250 日絕對（扣 1.07%） | 50 日 ≤−20% | 250 日 ≤−30% | 成交額中位（億） |', '|---|---|---|---|---|---|---|---|---|---|']
    for k, D in DD.items():
        for n, m in arms(D).items(): out.append(f'| {k} | {n} | {m.sum() / D.t.nunique():.1f} | {fm(lev(D, m, "e50"))} | {fm(lev(D, m, "e250"))} | {P(mm(D, m, "r50").mean() - .0107)}% | {P(mm(D, m, "r250").mean() - .0107)}% | {tail(D, m, 50):.1%} | {tail(D, m, 250):.1%} | {D.amt[m].median():.2f} |')
        out.append(f'| {k} | 股池 | {len(D) / D.t.nunique():.0f} | — | — | {P(mm(D, D.b, "r50").mean() - .0107)}% | {P(mm(D, D.b, "r250").mean() - .0107)}% | {tail(D, D.b, 50):.1%} | {tail(D, D.b, 250):.1%} | {D.amt.median():.2f} |')
    out += ['\n## 濾網比較（同月相減，點）', '| 樣本 | 比較 | 50 日 | 250 日 |', '|---|---|---|---|']; CM = lambda D: {'T_ld>0 − ≤0': (D.sp & D.L, D.sp & ~D.L), '離高≤5% − 其他': (D.sp & D.H, D.sp & ~D.H), '兩者都有 − 只有 T_ld>0': (D.sp & D.L & D.H, D.sp & D.L & ~D.H), '兩者都有 − SP 其他全部': (D.sp & D.L & D.H, D.sp & ~(D.L & D.H)), '兩者都有 − 只有離高≤5%': (D.sp & D.L & D.H, D.sp & ~D.L & D.H)}
    for k, D in DD.items():
        for n, (a, b) in CM(D).items(): out.append(f'| {k} | {n} | {fm(dif(D, a, b, "e50"))} | {fm(dif(D, a, b, "e250"))} |')
    D = DD['偶數（確認）']; ar = arms(D); cm = CM(D); a5, a25 = lev(D, ar['A SP 全部'], 'e50'), lev(D, ar['A SP 全部'], 'e250'); J1 = pos(a5) and pos(a25); f2 = lambda n: (lambda u, v: u[0] >= .01 and pos(u) and v[0] > 0 and min(v[3:]) > 0)(dif(D, *cm[n], 'e50'), dif(D, *cm[n], 'e250')); J2, C2 = f2('T_ld>0 − ≤0'), f2('離高≤5% − 其他'); f3 = lambda n: all(tail(D, ar[n], h) <= tail(D, ar['A SP 全部'], h) for h in HS); J3, C3 = f3('B ＋T_ld>0'), f3('C ＋離高≤5%'); pl = []; PL = []
    for q in (.75, .60): E = build(par == 0, q); u, v, w = lev(E, E.sp, 'e50'), dif(E, E.sp & E.L, E.sp & ~E.L, 'e50'), dif(E, E.sp & E.H, E.sp & ~E.H, 'e50'); x = dif(E, E.sp & E.L & E.H, E.sp & E.L & ~E.H, 'e50'); pl.append(min(u[3:]) > 0 and min(v[3:]) > 0); PL.append(f'- 門檻前 {1 - q:.0%}（每月 {E.sp.sum() / E.t.nunique():.0f} 檔）：SP {fm(u)}、T_ld>0 − ≤0 {fm(v)}、離高≤5% − 其他 {fm(w)}、兩者都有 − 只有 T_ld>0 {fm(x)}')
    J4 = all(pl); u = dif(D, *cm['兩者都有 − 只有 T_ld>0'], 'e50'); nD = ar['D 兩者都有'].sum() / D.t.nunique(); JD = u[0] >= .01 and pos(u) and nD >= 5; ck = lambda z: '✓' if z else '✗'; ok = J1 and J2 and J3 and J4
    out += ['\n## 高原（偶數，50 日）'] + PL; W = build(par == 0, worst=True); out += ['\n## 必報（偶數）', f'- 缺市值者全列入 SP：50 日 {fm(lev(W, W.sp, "e50"))}、250 日 {fm(lev(W, W.sp, "e250"))}']
    for n in list(ar)[:4]:
        m = ar[n]; q = D[m]; e1, e2 = (D[m & (D.bull == b)] for b in (True, False)); c1 = D[m & (D.e250 < D.e250.quantile(.99))]; mo = mm(D, m, 'm'); xm = DD['全部代碼'][DD['全部代碼'].x1].groupby('t').m.mean(); pm = D.groupby('t').m.mean(); al = pd.concat([mo, xm, pm], axis=1).dropna(); al.columns = list('sxp'); yy = q.groupby('y').e50.mean(); out.append(f'- {n}：與 X1 名單重疊 {q.x1.mean():.1%}；月報酬相關 X1 {al.s.corr(al.x):.2f}（減股池後 {(al.s - al.p).corr(al.x - al.p):.2f}）；200 日線上／下觸發 50 日 {P(e1.groupby("t").e50.mean().mean())}／{P(e2.groupby("t").e50.mean().mean())}、250 日 {P(e1.groupby("t").e250.mean().mean())}／{P(e2.groupby("t").e250.mean().mean())}；去掉 250 日最高 1% 後 {P(c1.groupby("t").e250.mean().mean())}；50 日逐年 ' + '、'.join(f'{y} {P(v)}' for y, v in yy.items()))
    J = [J1, J2, J3, J4]; out[1] = f'**SP＋T_ld>0：{"通過" if ok else "不通過"}；離高≤5%：判準 2 {ck(C2)}、3 {ck(C3)}；兩者都有優於只有 T_ld>0：{"是" if JD else "否"}（每月 {nD:.1f} 檔）**\n\n' + '\n'.join(f'- 判準 {i} {n}：{ck(v)}' for i, (n, v) in enumerate(zip(('SP 本身', 'T_ld>0 濾網', '尾部', '高原'), J), 1)) + '\n'
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'SP＋T_ld>0 {"通過" if ok else "不通過"} {"".join(map(ck, J))}：偶數 SP 50 日 {P(a5[0])}、250 日 {P(a25[0])}；兩者都有 − 只有 T_ld>0 {P(u[0])} {ck(JD)}')


if __name__ == '__main__': print(main()['summary'])
