# M-501：SP 反面（年增驚喜低＋貴）的弱勢與小量放空搭配——偶數確認；定義與判準見 registry_M.md。環境變數 M501_STAGE=odd：只用奇數核對程式，不碰偶數
import os, io, contextlib
from pathlib import Path


def main():
    nd = Path(__file__).resolve().parents[1] / 'workbench' / 'notes'; odd_only = os.environ.get('M501_STAGE') == 'odd'; G = {'__file__': str(nd / 'weak_stocks_timed.py'), '__name__': 'm501'}; src = (nd / 'weak_stocks_timed.py').read_text(encoding='utf-8'); b = io.StringIO()
    with contextlib.redirect_stdout(b): exec(src[:src.index("S, A, B, sig = state(); L = legs(W2)")], G)
    np, pd, U, X, dt, T, mi, allm, rk, op, HI, LO, CL, DH, FV, sid, TR, S_, y1, S12, LS, GP, dls, qi = (G[k] for k in ('np', 'pd', 'U', 'X', 'dt', 'T', 'mi', 'allm', 'rk', 'op', 'HI', 'LO', 'CL', 'DH', 'FV', 'sid', 'TR', 'S_', 'y1', 'S12', 'LS', 'GP', 'dls', 'qi')); R4F, amt, ATR = G['FT']['營收創高'], G['wb_amt'], G['f_']('atrp', n=20); par = np.asarray(G['d'].parity); Qodd = G['Q']; rng = np.random.default_rng(501)

    def build(sel, q=1 / 3):
        o = []
        for i in allm:
            a = int(dt.searchsorted((mi[i] + 1).start_time + pd.Timedelta(days=9), side='left'))
            if a + 51 >= T or a < 300: continue
            yr = dt[a].year
            if yr < 2007 or yr in (2013, 2014) or dt[a + 51] > pd.Timestamp('2024-11-24'): continue
            j = np.nonzero(U[a] & sel & np.isfinite(y1[i]) & np.isfinite(R4F[i]))[0]; k = max([x for x in range(len(qi)) if dls[x] <= dt[a]], default=-1)
            if k < 0: continue
            mv = S12[i, j] / np.exp(LS[i, j]); val, su = rk(rk(LS[i, j]) + rk(GP[k, j] / mv)), rk(S_[i, j]); ok = X.V[a + 1, j] & (X.OA[a + 1, j] > 0) & ~X.OS[a + 1, j]; fd = FV.index.searchsorted(dt[a], side='right') - 1; fv = FV.iloc[fd].reindex(sid[j]).to_numpy(float) if fd >= 0 else np.full(len(j), np.nan)
            D = dict(t=a, y=yr, j=j, b=ok, am=rk(amt[a, j]), vo=rk(ATR[a, j]), fv=fv, G3=(su <= q) & (val <= q))
            for h in (20, 50): z = op(a + 1 + h, j) / op(a + 1, j) - 1; z = np.where(ok, z, np.nan); D[f'r{h}'] = z; D[f'm{h}'] = z - (TR[a + h] / TR[a] - 1)
            o.append(pd.DataFrame(D)[lambda z: z.b])
        return pd.concat(o, ignore_index=True)

    def bs(v):
        z = pd.DataFrame(dict(v=v.to_numpy(float), y=dt[v.index].year)).dropna(); M = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([M[x].sum(0) for x in rng.integers(0, len(M), (4000, len(M)))]); w = w[:, 0] / w[:, 1]; return z.v.mean() * 100, *(np.percentile(w, [5, 95]) * 100), z.v[z.y <= 2015].mean() * 100, z.v[z.y > 2015].mean() * 100
    mth = lambda D, c: D.dropna(subset=[c]).groupby('t')[c].mean(); fm = lambda x: f'{x[0]:+.2f}（{x[1]:+.2f}～{x[2]:+.2f}；{x[3]:+.2f}／{x[4]:+.2f}）'; neg = lambda x: x[0] < 0 and max(x[3:]) < 0; ck = lambda z: '✓' if z else '✗'

    def match(D):
        o = {}
        for t, q in D.groupby('t'):
            z, g, v, a = q.r20.to_numpy(), q.G3.to_numpy(), q.vo.to_numpy(), q.am.to_numpy(); ok = np.isfinite(z) & np.isfinite(v) & np.isfinite(a); c, u = np.nonzero(~g & ok)[0], np.nonzero(g & ok)[0]
            if len(u) and len(c) > 5: k = c[np.argsort(np.abs(v[u][:, None] - v[c]) + np.abs(a[u][:, None] - a[c]), 1)[:, :5]]; o[t] = (z[u] - z[k].mean(1)).mean()
        return bs(pd.Series(o))
    acct, legs, sh, md, an, state = (G[k] for k in ('acct', 'legs', 'sh', 'md', 'an', 'state')); Y, ALL, NO = None, np.ones(T, bool), np.zeros(T, bool)

    def use(D): G['Q'] = D; G['ts'] = sorted(D.t.unique()); G['st'] = G['ts'][0] + 1; return G['days'][G['st']:G['END'] + 1].year.to_numpy()

    def port(D, m, S, w, c=.0015, start=None):
        Y = use(D); L = legs(m); r, mc, ex = acct(S, L, w, c); r0, *_ = acct(NO, L, w); u, *_ = acct(S, L, 1., c, solo=True); s = 0 if start is None else start; r, r0, u, Y = (x[s:] for x in (r, r0, u, Y)); p = [np.ones(len(Y), bool), Y <= 2015, Y > 2015]; d_ = [sh(r[k]) - sh(r0[k]) for k in p]; return dict(sr=sh(r), d=d_, dd=md(r), dd0=md(r0), an=an(r), an0=an(r0), sr0=sh(r0), mc=mc, ex=ex, sdd=md(u), san=an(u), u=u, Y=Y)
    fp = lambda z: f'{z["sr"]:.2f}（差 {z["d"][0]:+.2f}；{z["d"][1]:+.2f}／{z["d"][2]:+.2f}）｜{z["dd"]:.1f}%（放現金 {z["dd0"]:.1f}%）｜{z["an"]:+.1f}%（{z["an0"]:+.1f}%）｜{z["mc"]}｜{z["san"]:+.1f}%／{z["sdd"]:.1f}%'
    # 程式核對：奇數重現 O-220
    O = build(par == 1); w2 = lambda D: D.G3 & (D.am > 2 / 3); c1 = abs(mth(O[O.G3], 'm20').mean() - mth(Qodd[Qodd.G3], 'm20').mean()); assert len(O) == len(Qodd) and c1 < 1e-12 and int(O.G3.sum()) == int(Qodd.G3.sum()), ('奇數與 O-220 不一致', len(O), len(Qodd), c1)
    SS = {'奇數（探索）': O} if odd_only else {'偶數（確認）': build(par == 0), '奇數（探索）': O, '全部代碼': build(np.ones(len(par), bool))}; S_t = None; out = ['# M-501：SP 反面（弱股）與小量放空——偶數確認\n', '', '## 弱勢（減大盤報酬指數，%；括號＝90% 區間；2007–15／2016–24）', '| 樣本 | 每月檔數 | 20 日 | 50 日 | 同波動配對 20 日 | 成交額前 1/3：20 日 | 50 日 | 50 日漲≥20%：弱股／股池 |', '|---|---|---|---|---|---|---|---|']; R = {}
    for k, D in SS.items():
        g, l = D[D.G3], D[w2(D)]; e = [bs(mth(g, 'm20')), bs(mth(g, 'm50')), match(D), bs(mth(l, 'm20')), bs(mth(l, 'm50'))]; up = ((g.r50 >= .2).mean(), (D.r50 >= .2).mean()); R[k] = (e, up); out.append(f'| {k} | {len(g) / D.t.nunique():.0f} | ' + ' | '.join(fm(x) for x in e) + f' | {up[0]:.1%}／{up[1]:.1%} |')
    out += ['\n## 搭配 X1＋SP（每年初調回 20%；空成交額前 1/3 的 SP 反面）', '| 樣本 | 做法 | 夏普（減放現金；兩期差）｜回撤｜年化｜追繳日｜只空 1 倍 年化／回撤 |', '|---|---|---|']; Pm = {}
    for k, D in SS.items():
        St = state()[0]
        for n, S, w, c in (('一直空 0.2 倍', ALL, .2, .0015), ('一直空 0.2 倍、成本 0.30%', ALL, .2, .003), ('一直空 0.5 倍', ALL, .5, .0015), ('使用者擇時 0.2 倍', St, .2, .0015), ('使用者擇時 0.5 倍', St, .5, .0015)): z = port(D, w2(D), S, w, c); Pm[k, n] = z; out.append(f'| {k} | {n}（平均曝險 {z["ex"]:.2f}） | {fp(z)} |')
    out += ['\n## 股票期貨版（一直空 0.2 倍；從第一個 ≥3 檔的月份起算）', '| 樣本 | 門檻 | 有做月份、每月檔數 | 20 日減大盤 | 夏普（減放現金；兩期差）｜回撤｜年化｜追繳日｜只空 1 倍 年化／回撤 |', '|---|---|---|---|---|']; Fu = {}
    for k, D in SS.items():
        for q in (50, 10): m = D.G3 & (D.fv >= q); n = m.groupby(D.t).sum(); n = n[n >= 3]; Y = use(D); z = port(D, m, ALL, .2, start=int(n.index[0] + 1 - G['st'])); Fu[k, q] = (z, n.mean()); out.append(f'| {k} | ≥{q} 口 | {len(n)} 月、{n.mean():.1f} 檔 | {fm(bs(mth(D[m & D.t.isin(n.index)], "m20")))} | {fp(z)} |')
    if odd_only: return dict(summary='\n'.join(out), n_variants=0, headline='（只核對奇數）')
    D = SS['偶數（確認）']; (a, b5, ma, l2, l5), up = R['偶數（確認）']; J1 = neg(a) and a[2] < 0 and neg(b5) and b5[2] < 0 and max(ma[3:]) < 0; J2 = neg(l2) and neg(l5); J3 = up[0] <= up[1] + .03; z = Pm['偶數（確認）', '一直空 0.2 倍']; J4 = z['d'][0] >= .10 and min(z['d'][1:]) > 0 and z['dd'] >= z['dd0'] and z['mc'] == 0; pl = []; out += ['\n## 高原（偶數，20 日減大盤）']
    for q in (.25, .40): E = build(par == 0, q); x = bs(mth(E[E.G3], 'm20')); pl.append(neg(x)); out.append(f'- 門檻前 {q:.0%}（每月 {E.G3.sum() / E.t.nunique():.0f} 檔）：{fm(x)}')
    J = [J1, J2, J3, J4, all(pl)]; y_, n_ = Fu['全部代碼', 50]; K = [n_ >= 8, y_['d'][0] >= .05 and min(y_['d'][1:]) >= 0, y_['dd'] >= y_['dd0'], y_['mc'] == 0]; u, YY = z['u'], z['Y']; out += ['\n## 只空 1 倍分年（偶數、成交額前 1/3，%）', '、'.join(f'{y}:{(np.prod(1 + u[YY == y]) - 1) * 100:+.0f}' for y in np.unique(YY))]; g = D[D.G3]; out += ['\n## 偶數弱股 20 日減大盤分年', '、'.join(f'{y}:{v * 100:+.1f}' for y, v in mth(g, 'm20').groupby(dt[mth(g, 'm20').index].year).mean().items())]
    out[1] = f'**SP 反面：{"確認" if all(J) else "不通過"}；股票期貨版：{"通過" if all(K) else "不通過"}**\n\n' + '\n'.join(f'- 判準 {i} {n}：{ck(v)}' for i, (n, v) in enumerate(zip(('弱勢', '成交額前 1/3 也成立', '軋空', '搭配', '高原'), J), 1)) + f'\n- 股票期貨版 ①檔數 ②夏普 ③回撤 ④追繳：{"".join(map(ck, K))}（全部代碼每月 {n_:.1f} 檔）\n'
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'SP 反面 {"確認" if all(J) else "不通過"} {"".join(map(ck, J))}：偶數 20 日減大盤 {a[0]:+.2f}、搭配 0.2 倍夏普差 {z["d"][0]:+.2f}；股票期貨版 {"".join(map(ck, K))}')


if __name__ == '__main__': print(main()['summary'])
