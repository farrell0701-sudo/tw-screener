# M-502：反 SP 小契約版（一口 ≤15 萬、日量 ≥10 口、0.2 倍）；定義與判準見 registry_M.md
import os, io, contextlib, textwrap
from pathlib import Path


def main():
    ed = Path(__file__).resolve().parent; t_ = (ed / 'M501.py').read_text(encoding='utf-8'); N = {'__file__': str(ed / 'M501.py'), 'Path': Path, 'os': os, 'io': io, 'contextlib': contextlib}
    exec(textwrap.dedent(t_[t_.index("    nd = Path"):t_.index("    # 程式核對")]), N); G, np, pd = N['G'], N['np'], N['pd']; build, use, legs, sh, md, an, dt, T, par = (N[k] for k in ('build', 'use', 'legs', 'sh', 'md', 'an', 'dt', 'T', 'par')); ALL = np.ones(T, bool); days, END, C_ = G['days'], G['END'], G['C_']; rng = np.random.default_rng(502); price = np.asarray(G['wb'].f('price_raw').a, float)
    XD = pd.read_pickle(ed.parent / 'cache/x1sp_daily.pkl').reindex(pd.DatetimeIndex(dt[:T])).fillna(0); D = build(np.ones(len(par), bool)); D['lot'] = price[D.t, D.j] * 2000 / 1e4; m = D.G3 & (D.fv >= 10) & (D.lot <= 15); n = m.groupby(D.t).sum(); nz = n[n >= 3]; m &= D.t.isin(nz.index); use(D); st = G['st']; s0 = int(nz.index[0] + 1 - st); yr = days[st:END + 1].year.to_numpy()

    def acct(L, wm, c, solo=False):   # 每月名目＝wm×主策略；每年初調回 1/6、上限 3 倍；回傳日報酬、追繳日、每月空單損益（占主策略）
        rc, ro, ri, nl, ok = L; M, e, q = (0., 1., 0.) if solo else (5 / 6, 1 / 6, 0.); tot, mc, yy, mo, e0, M0 = [], 0, None, {}, 0., 1.; y = days.year.to_numpy(); main = G['main']; cur = None
        for d in range(st, END + 1):
            if q > 0 and (not ok[d] or nl[d]): e -= q * ro[d] + q * (1 + ro[d]) * c; mo[cur] = (e - e0) / M0; q = 0.
            elif q > 0: e -= q * rc[d]; q *= 1 + rc[d]
            if not solo and y[d] != yy:
                if q > 0: mo_ = (e - e0) / M0
                s = M + e; M, e = s * 5 / 6, s / 6; yy = y[d]
                if q > 0: e0, M0 = e - mo_ * M, M
            if ok[d] and nl[d]: e0, M0, cur = e, (e if solo else M), d; q = wm[d] * e if solo else min(wm[d] * M, 3 * max(e, 0)); e -= q * c + q * ri[d]; q *= 1 + ri[d]
            M *= 1 + main[d]; tot.append(M + e); mc += (not solo) and q > 0 and e < .2 * q
        t = np.array(tot); return (np.diff(np.r_[1., t]) / np.r_[1., t[:-1]])[s0:], mc, pd.Series(mo)

    def cash(k):
        M, C, t, yy = k, 1 - k, [], None; y = days.year.to_numpy()
        for d in range(st, END + 1):
            if y[d] != yy: s = M + C; M, C = s * k, s * (1 - k); yy = y[d]
            M *= 1 + G['main'][d]; t.append(M + C)
        t = np.array(t); return (np.diff(np.r_[1., t]) / np.r_[1., t[:-1]])[s0:]
    CG = {}

    def same(a):      # 年化相同的現金版（先算格點再內插投入比例）
        key = id(G['main']); g = CG.setdefault(key, [(k, an(cash(k))) for k in np.linspace(.3, 1, 15)]); k = float(np.interp(a, [v for _, v in g], [v for v, _ in g])); return k, cash(k)
    Y = yr[s0:]; P3 = [np.ones(len(Y), bool), Y < 2018, Y >= 2018]; W = np.full(T, .2); L = legs(m); f3 = lambda r: f'{sh(r):.2f}／{md(r):.1f}%／{an(r):+.1f}%'; ck = lambda z: '✓' if z else '✗'

    def cmp(L, wm, c): r, mc, mo = acct(L, wm, c); k, q = same(an(r)); return r, q, k, mc, mo, [sh(r[p]) - sh(q[p]) for p in P3]
    n15 = n[[dt[t].year >= 2015 for t in n.index]]; J1 = (n15 >= 3).mean() >= .8 and nz.mean() >= 4; out = ['# M-502：反 SP 小契約版\n', '', f'- 期間 {str(days[st + s0])[:10]}～{str(days[END])[:10]}；有做 {len(nz)} 個月、平均 {nz.mean():.1f} 檔、一口中位 {D.lot[m].median():.1f} 萬、一組合計中位 {D.lot[m].groupby(D.t[m]).sum().median():.0f} 萬；2015 年起 ≥3 檔的月份 {(n15 >= 3).mean():.0%}', '\n## 搭配（空 0.2 倍；夏普／回撤／年化）', '| 主策略 | 成本每邊 | 搭配後 | 同年化現金版（投入） | 夏普差（–2017／2018–） | 回撤差 | 追繳日 | 單月最大虧損（占主策略） |', '|---|---|---|---|---|---|---|---|']; V = {}
    drops = []
    for _ in range(200):
        q = m.copy(); q.loc[[rng.choice(g) for _, g in D.index[m].to_series().groupby(D.t[m])]] = False; drops.append(q)
    # 少一檔後可能只剩 2 檔：legs 需 ≥3 檔才算，改用把被拿掉者的權重分給其他檔（直接以剩餘股票等權），門檻放寬為 2 檔
    def legs2(msk):
        rc, ro, ri, nl, ok = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T, bool), np.zeros(T, bool); ts, Q, OA_ = G['ts'], G['Q'], G['OA_']
        for a, b in zip(ts, ts[1:] + [None]):
            b = min(b if b is not None and b - a < 30 else a + 21, END - 1); j = Q.j[(Q.t == a) & msk].to_numpy(); j = j[C_[a + 1, j] > 0]
            if len(j) < 1: continue
            P = pd.DataFrame(np.vstack([OA_[a + 1, j], C_[a + 1:b + 1, j], OA_[b + 1, j]])).ffill().to_numpy(); v = (P / P[0]).mean(1); s, e = a + 1, b + 1; vo = (pd.DataFrame(OA_[s:e, j]).fillna(pd.DataFrame(P[1:-1])).to_numpy() / P[0]).mean(1)
            ri[s:e] = v[1:-1] / vo - 1; ro[s + 1:e] = vo[1:] / v[1:-2] - 1; rc[s + 1:e] = v[2:-1] / v[1:-2] - 1; ro[e] = v[-1] / v[-2] - 1; nl[s] = True; ok[s:e] = True
        return rc, ro, ri, nl, ok
    assert all(np.allclose(a, b) for a, b in zip(legs2(m), L)), 'legs2 與 M-501 的 legs 不一致'
    LD = [legs2(q) for q in drops]
    for mn, nm in (('X1', 'X1 單做'), ('組合', 'X1＋SP 各半')):
        G['main'] = XD[mn].to_numpy()
        for c in (.003, .0015, .005):
            r, q, k, mc, mo, d_ = cmp(L, W, c); out.append(f'| {nm} | {c:.2%} | {f3(r)} | {f3(q)}（{k:.0%}） | {d_[0]:+.2f}（{d_[1]:+.2f}／{d_[2]:+.2f}） | {md(r) - md(q):+.1f} | {mc} | {mo.min() * 100:.1f}% |')
            if c == .003: V[mn] = [J1, d_[0] >= .10 and min(d_[1:]) > 0, md(r) >= md(q) + 2, mc == 0, None]; base = (r, q, mo, d_)
        z = np.array([cmp(l, W, .003)[5][0] for l in LD]); V[mn][4] = (z > 0).mean() >= .9 and base[2].min() >= -.04; V[mn, 'x'] = (base, z)
    out += ['\n## 判準']
    for mn, nm in (('X1', 'X1 單做'), ('組合', 'X1＋SP 各半')): b, z = V[mn, 'x']; out.append(f'- {nm}：{"".join(map(ck, V[mn]))}（①檔數 ②夏普 ③回撤 ④追繳 ⑤不靠單檔）；每月少一檔 200 次：夏普差 中位 {np.median(z):+.2f}（5～95% {np.percentile(z, 5):+.2f}～{np.percentile(z, 95):+.2f}）、>0 {(z > 0).mean():.0%}')
    G['main'] = XD['組合'].to_numpy(); u, _, mu = acct(L, np.ones(T), .003, solo=True); mo = V['組合', 'x'][0][2]; w3 = mo.nsmallest(3); out += ['\n## 只空 1 倍（成本 0.30%）', f'- 年化 {an(u):+.1f}%、回撤 {md(u):.1f}%、夏普 {sh(u):.2f}', '- 分年：' + '、'.join(f'{y}:{(np.prod(1 + u[Y == y]) - 1) * 100:+.0f}' for y in np.unique(Y)), '- 最慘 3 個月（占主策略 %、當月檔數）：' + '、'.join(f'{str(days[d])[:7]} {v * 100:+.1f}（{int(n[d - 1])} 檔）' for d, v in w3.items()), f'- 20 日減大盤：{(D.m20[m].groupby(D.t[m]).mean()).mean() * 100:+.2f}%（成本每月 0.6%）；同範圍一口 >15 萬者 {(D[D.G3 & (D.fv >= 10) & (D.lot > 15)].groupby("t").m20.mean()).mean() * 100:+.2f}%']
    out += ['\n## 整數口數（每檔 1 口、隨機順序加到 ≤0.25 倍為止；60 次中位；成本 0.30%）', '| 主策略 | 本金 | 每月檔數 | 名目倍數 | 夏普差（5～95%） | 回撤差 |', '|---|---|---|---|---|---|']; ts = nz.index; IX = {t: D.index[m & (D.t == t)].to_numpy() for t in ts}; lot = D.lot
    for cap in (100, 200, 300):
        res = {'X1': [], '組合': []}; cn, wt = [], []
        for _ in range(60):
            keep, wm = [], np.zeros(T)
            for t in ts:
                s = 0; k = []
                for i in rng.permutation(IX[t]):
                    if s + lot[i] <= .25 * cap: k.append(i); s += lot[i]
                keep += k; wm[t + 1] = s / cap; cn.append(len(k)); wt.append(s / cap)
            q = pd.Series(False, index=D.index); q.loc[keep] = True; l = legs2(q)
            for mn in res: G['main'] = XD[mn].to_numpy(); r, qq, *_x, d_ = cmp(l, wm, .003); res[mn].append((d_[0], md(r) - md(qq)))
        for mn, nm in (('X1', 'X1 單做'), ('組合', 'X1＋SP 各半')): z = np.array(res[mn]); out.append(f'| {nm} | {cap} 萬 | {np.mean(cn):.1f} | {np.mean(wt):.2f} | {np.median(z[:, 0]):+.2f}（{np.percentile(z[:, 0], 5):+.2f}～{np.percentile(z[:, 0], 95):+.2f}） | {np.median(z[:, 1]):+.1f} |')
    A, B = all(V['X1']), all(V['組合']); out[1] = f'**X1 單做：{"通過（半驗證）" if A else "不通過"}；X1＋SP 各半：{"通過（半驗證）" if B else "不通過"}**\n'
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'小契約版 X1 {"".join(map(ck, V["X1"]))}、X1＋SP {"".join(map(ck, V["組合"]))}；夏普差 {V["X1", "x"][0][3][0]:+.2f}／{V["組合", "x"][0][3][0]:+.2f}')


if __name__ == '__main__': print(main()['summary'])
