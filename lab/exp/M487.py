# M-487：股池內「距 52 週高 ≤ 5%」檔數 vs 之後的大盤、整體股池、近高股、策略報酬。判準見 registry_M.md M-487。
import sys, io, contextlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('workbench', 'kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
warnings.filterwarnings('ignore')
S0, SEND, SPLIT = pd.Timestamp('2005-02-01'), pd.Timestamp('2024-08-23'), pd.Timestamp('2016-01-01'); H = 20; NB = 2000; CI = 98.3
LAST = pd.Timestamp('2024-11-22'); FIX = [(0, 2), (3, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 50), (51, 9999)]
pp = lambda x, d=2: '—' if x is None or not np.isfinite(x) else f'{x * 100:+.{d}f}'
P0 = lambda x: '—' if x is None or not np.isfinite(x) else f'{x:.0%}'


def nw(y, X, L=3):
    ok = np.isfinite(y) & np.isfinite(X).all(1); y, X = y[ok], X[ok]; Z = np.column_stack([np.ones(len(y)), X]); XX = np.linalg.inv(Z.T @ Z); b = XX @ Z.T @ y; u = (y - Z @ b)[:, None] * Z
    M = u.T @ u
    for l in range(1, L + 1): G = u[l:].T @ u[:-l]; M += (1 - l / (L + 1)) * (G + G.T)
    return b[1:], b[1:] / np.sqrt(np.diag(XX @ M @ XX))[1:], len(y)


def main():
    import wb
    wb.plt = None
    with contextlib.redirect_stdout(io.StringIO()): wb.init(); um = wb._mask(wb.universe(min_amt_q=0.2, parity='all'))
    B = Base(); W = wb._d(); assert list(B.keys) == list(W.keys); d = B.dates; T = len(d); X1 = full.FullSim(engine.load_spec('x_dh5'), B)
    C = W.C; e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
    SP = np.where(pd.DataFrame(C).expanding().count().to_numpy() >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
    QT = np.isfinite(SP) & np.isfinite(AP) & (((SP >= 10) & (AP < 2.5)) | ((SP >= 30) & (SP < 50) & (AP >= 2.5) & (AP < 4.26)))
    U = np.asarray(B.get('U'), bool); V = np.asarray(B.get('VALID'), bool); DH = np.asarray(B.get('DHC250'), np.float64); NH = V & np.isfinite(DH) & (DH >= -.05); R4 = np.asarray(B.get('R4M'), np.float64)
    rev = np.zeros_like(U)
    for t in range(T):
        jj = np.nonzero(U[t] & np.isfinite(R4[t]))[0]
        if len(jj) > 50: rev[t, jj[R4[t, jj] >= np.quantile(R4[t, jj], .9)]] = True
    POOL = {'T_ld 池': np.asarray(B.get('pool'), bool) & V, '階梯池': um & QT & V, '營收池': rev & V}
    # --- 報酬
    Cf = np.asarray(B.get('CAff'), np.float64); m = np.asarray(B.get('TAIEX_TR_RET'), np.float64); mi = np.cumprod(1 + m)
    e = int(d.searchsorted(LAST, 'right')); idx = np.arange(int(d.searchsorted(S0)), int(d.searchsorted(SEND, 'right')))      # e＝可用資料終點
    assert idx[-1] + 1 + 60 <= e
    fw = lambda s: np.array([s[t + 1 + H] / s[t + 1] - 1 for t in idx]); mk = fw(mi); mdd = np.array([(mi[t + 2:t + 62] / mi[t + 1]).min() - 1 for t in idx])
    def basket(M):
        o = np.full(len(idx), np.nan)
        for k, t in enumerate(idx):
            j = M[t]
            if j.any(): x = Cf[t + 1 + H, j] / Cf[t + 1, j] - 1; o[k] = np.nanmean(x)
        return o
    def strat(s): s = pd.Series(s).reindex(d).fillna(0).to_numpy(); return np.cumprod(1 + s)
    sx = strat(pd.concat([X1.path(p, 1000)[0] for p in range(20)], axis=1).fillna(0).mean(axis=1)); s2 = strat(engine.make_sim('x1', B).run(20)['mean']); s1 = strat(engine.make_sim('v41', B).run(20)['mean'])
    STR = {'T_ld 池': {'T2': s2, 'T1': s1}, '階梯池': {}, '營收池': {'X1 主候選': sx}}
    main.pools, main.strs, main.nh = POOL, STR, NH                     # 供 M488_chart.py
    ma = pd.Series(np.asarray(B.get('TAIEX_P'), np.float64)).rolling(200).mean().to_numpy(); ix = np.asarray(B.get('TAIEX_P'), np.float64); bull = (np.r_[np.nan, ix[:-1]] > np.r_[np.nan, ma[:-1]]).astype(float)
    Ub = (NH & U).sum(1) / np.maximum(U.sum(1), 1)
    D = d[idx]; ex = np.asarray(D < SPLIT); per = {'2005–15': ex, '2016–24': ~ex}; rng = np.random.default_rng(5); nb = int(np.ceil(len(idx) / 60)); BI = [((rng.integers(0, len(idx) - 60, nb)[:, None] + np.arange(60)).ravel()[:len(idx)]) for _ in range(NB)]
    rd = [t for t in X1.rd if t >= idx[0] and t + 1 < e]
    out = ['# M-487：近高檔數（距 52 週高 ≤ 5%）vs 之後的大盤、股池、策略\n', '@@', f'- 訊號 {D[0].date()}～{D[-1].date()}，每日 {len(idx):,} 天；報酬單位＝點（%），20 個交易日；無條件大盤平均 2005–15 {pp(mk[ex].mean())}、2016–24 {pp(mk[~ex].mean())}']
    judge = []; curves = {}; keep = main.keep = {}; main.full = {}; main.ctx = dict(d=d, idx=idx, mi=mi, mdd=mdd, ex=ex, BI=BI, Cf=Cf, um=um & V)
    for pn, M in POOL.items():
        cnt = (M & NH).sum(1); sz = M.sum(1); c = cnt[idx].astype(float); TG = {'大盤': mk, '整體股池': basket(M), '近高股': basket(M & NH)} | {k: fw(s) for k, s in STR[pn].items()}
        edg = np.quantile(c[ex], [.2, .4, .6, .8]); q = np.searchsorted(edg, c, side='left'); lo5, lo10 = np.quantile(c[ex], [.05, .10]); lo = q == 0
        out += [f'\n## {pn}', f'池檔數中位 2005–15 {np.median(sz[idx][ex]):.0f}、2016–24 {np.median(sz[idx][~ex]):.0f}；近高檔數中位 {np.median(c[ex]):.0f}、{np.median(c[~ex]):.0f}']
        def rows(groups, pk):
            r = []
            for n, k in groups:
                k = k & pk
                r.append({'組': n, '天數': int(k.sum())} | {a: pp(np.nanmean(v[k])) if k.sum() >= 20 and np.isfinite(v[k]).any() else '—' for a, v in TG.items()} | {'60日跌≥10%': P0((mdd[k] <= -.10).mean()) if k.sum() >= 20 else '—'})
            return pd.DataFrame(r).to_markdown(index=False)
        E = [-1, *edg, np.inf]; gn = [(f'Q{i + 1}（{int(np.floor(E[i])) + 1}～{"" if i == 4 else int(np.floor(E[i + 1]))}檔）', q == i) for i in range(5)] + [(f'　最低 5%（≤{int(lo5)}）', c <= lo5), (f'　最低 10%（≤{int(lo10)}）', c <= lo10), (f'　10～20%（{int(lo10) + 1}～{int(edg[0])}）', lo & (c > lo10))]
        for k, v in per.items(): out += [f'\n**五分位（切點用 2005–15 定）{k}**\n', rows(gn, v)]
        for k, v in per.items(): out += [f'\n**固定檔數 {k}**\n', rows([(f'{a}～{b if b < 9999 else ""}檔', (c >= a) & (c <= b)) for a, b in FIX], v)]
        # 判準 1～3
        dl = {k: np.nanmean(mk[lo & v]) - np.nanmean(mk[(q == 4) & v]) for k, v in per.items()}; hr = lambda k: (mdd[k] <= -.10).mean() if k.any() else np.nan
        rk = {k: (hr(lo & v), hr((q == 4) & v)) for k, v in per.items()}
        bs = np.array([(mk[b][q[b] == 0].mean() - mk[b][q[b] == 4].mean(), (mdd[b][q[b] == 0] <= -.1).mean() - (mdd[b][q[b] == 4] <= -.1).mean()) if (q[b] == 0).any() and (q[b] == 4).any() else (np.nan, np.nan) for b in BI])
        ci = np.nanpercentile(bs, [(100 - CI) / 2, 100 - (100 - CI) / 2], axis=0)
        j1 = all(v <= -.01 for v in dl.values()) and ci[1, 0] < 0; j2 = all(a >= 1.5 * b and a > 0 for a, b in rk.values()) and ci[0, 1] > 0
        sp = {k: pd.Series([np.nanmean(mk[(q == i) & v]) for i in range(5)]).corr(pd.Series(range(5)), method='spearman') for k, v in per.items()}
        lw = {k: (np.nanmean(mk[(c <= lo10) & v]), np.nanmean(mk[lo & (c > lo10) & v])) for k, v in per.items()}; j3 = all(x >= .7 for x in sp.values()) and all(a < b for a, b in lw.values())
        # B 門檻曲線
        cur = {k: [(mk[(c <= n) & v].mean() - mk[v].mean()) if ((c <= n) & v).sum() >= 60 else np.nan for n in range(1, 61)] for k, v in per.items()}; curves[pn] = cur; keep[pn] = (D, c, mk, mdd, TG['整體股池']); main.full[pn] = dict(cnt=cnt, sz=sz, TG=TG, q=q)      # keep：供 M487_check.py
        good = [n for n in range(1, 61) if all(np.isfinite(cur[k][n - 1]) and cur[k][n - 1] <= -.005 for k in per)]
        out += ['\n**門檻曲線：檔數 ≤ N 時大盤 20 日報酬 − 無條件平均（點）**\n', pd.DataFrame([{'期間': k} | {f'≤{n}': pp(cur[k][n - 1]) for n in (2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60)} for k in per]).to_markdown(index=False), f'\n符合「兩期都 ≤ −0.5 點」的 N：{("最大 " + str(max(good)) + "（" + str(len(good)) + " 個 N 符合：" + str(good[0]) + "～" + str(good[-1]) + "）") if good else "沒有"}']
        # C 月中
        rr = []; per_t = np.array([rd[i] for i in range(len(rd) - 2) if rd[i + 2] + 1 < e]); n2 = np.array([(rd[i + 1] + 1, rd[i + 2] + 1) for i in range(len(rd) - 2) if rd[i + 2] + 1 < e])
        def ptgt(nm, kk):
            if nm == '大盤': return mi[n2[:, 1]] / mi[n2[:, 0]] - 1
            if nm in STR[pn]: s = STR[pn][nm]; return s[n2[:, 1]] / s[n2[:, 0]] - 1
            Z = M if nm == '整體股池' else M & NH; o = []
            for (a, b) in n2: j = Z[a - 1]; o.append(np.nanmean(Cf[b, j] / Cf[a, j] - 1) if j.any() else np.nan)     # 下期起點（換股日）的池
            return np.array(o)
        pe = np.asarray(d[per_t] < SPLIT); jt = {}
        for nm in TG:
            y = ptgt(nm, 0)
            for k in (5, 10, 15):
                x = cnt[np.minimum(per_t + k, n2[:, 0] - 2)].astype(float); x0 = cnt[per_t].astype(float); z = (x - x.mean()) / x.std(); dz = (x - x0) / np.maximum(x0, 5); dz = np.clip(dz, -1, 3); dz = (dz - dz.mean()) / dz.std()
                b, t, n = nw(y, z[:, None]); b1 = nw(y[pe], z[pe][:, None])[0][0]; b2 = nw(y[~pe], z[~pe][:, None])[0][0]; bd, td, _ = nw(y, dz[:, None]); f1 = nw(y[pe], dz[pe][:, None])[0][0]; f2 = nw(y[~pe], dz[~pe][:, None])[0][0]
                rr.append({'下期目標': nm, '第幾日': k, '期數': n, '檔數係數': pp(b[0]), 't': f'{t[0]:+.1f}', '兩期係數': f'{pp(b1)}／{pp(b2)}', '變化係數': pp(bd[0]), '變化 t': f'{td[0]:+.1f}', '變化兩期': f'{pp(f1)}／{pp(f2)}'}); jt[(nm, k)] = abs(t[0]) >= 2.4 and b1 * b2 > 0
        j4 = jt[('大盤', 10)] or jt[('整體股池', 10)]
        out += ['\n**月中監視 → 下一個換股期（係數＝檔數多 1 個標準差，下期報酬多幾點）**\n', pd.DataFrame(rr).to_markdown(index=False)]
        # 對照
        dc = np.log((cnt[idx] + 5) / (cnt[idx - H] + 5)); past = mi[idx] / mi[idx - H] - 1; s5 = slice(None, None, H); a = lambda x, y, k: np.corrcoef(x[k], y[k])[0, 1]
        z = lambda x: (x - np.nanmean(x)) / np.nanstd(x); g = np.arange(0, len(idx), H); Xc = np.column_stack([z(c), z(Ub[idx]), bull[idx]]); b, t, n = nw(mk[g], Xc[g]); k10 = c >= 10
        hl = {nm: [np.nanmean(v[lo & p_]) - np.nanmean(v[(q == 4) & p_]) for p_ in per.values()] for nm, v in TG.items()}; hl10 = {nm: [np.nanmean(v[lo & p_ & k10]) - np.nanmean(v[(q == 4) & p_ & k10]) if (lo & p_ & k10).sum() >= 20 else np.nan for p_ in per.values()] for nm, v in TG.items()}
        out += ['\n**最低 1/5 − 最高 1/5（20 日，點；2005–15／2016–24）**\n', pd.DataFrame([{'目標': nm, '全部日子': f'{pp(hl[nm][0])}／{pp(hl[nm][1])}', '只看檔數 ≥ 10': f'{pp(hl10[nm][0])}／{pp(hl10[nm][1])}'} for nm in TG]).to_markdown(index=False),
                f'\n- 同步還是領先：檔數 20 日變化與「同 20 日」大盤相關 {a(dc, past, ex):+.2f}／{a(dc, past, ~ex):+.2f}；與「之後 20 日」大盤 {a(dc, mk, ex):+.2f}／{a(dc, mk, ~ex):+.2f}；檔數水準與之後 20 日 {a(c, mk, ex):+.2f}／{a(c, mk, ~ex):+.2f}',
                f'- 控制全市場近高占比與 200 日線後，池內檔數係數 {pp(b[0])}（t {t[0]:+.1f}）；全市場近高占比 {pp(b[1])}（t {t[1]:+.1f}）；檔數與全市場近高占比相關 {np.corrcoef(c, Ub[idx])[0, 1]:.2f}']
        sc = pd.Series(c / np.maximum(sz[idx], 1)); er = np.quantile(sc[ex], [.2, .8]); out.append(f'- 改用占比：最低 1/5 − 最高 1/5 大盤 {pp(mk[(sc <= er[0]) & ex].mean() - mk[(sc > er[1]) & ex].mean())}／{pp(mk[(sc <= er[0]) & ~ex].mean() - mk[(sc > er[1]) & ~ex].mean())}；60 日跌≥10% {P0(hr(np.asarray(sc <= er[0]) & ex))} vs {P0(hr(np.asarray(sc > er[1]) & ex))}／{P0(hr(np.asarray(sc <= er[0]) & ~ex))} vs {P0(hr(np.asarray(sc > er[1]) & ~ex))}')
        if pn == '營收池': k = ex & ~np.isin(D.year, (2013, 2014)); out.append(f'- 排除 2013～2014：2005–15 大盤最低 − 最高 {pp(mk[lo & k].mean() - mk[(q == 4) & k].mean())}')
        ue = np.quantile(Ub[idx][ex], [.2, .8]); ul, uh = Ub[idx] <= ue[0], Ub[idx] > ue[1]
        judge.append({'股池': pn, '1 報酬（兩期差）': f'{pp(dl["2005–15"])}／{pp(dl["2016–24"])}，區間 {pp(ci[0, 0])}～{pp(ci[1, 0])} {"✓" if j1 else "✗"}', '2 風險（最低 vs 最高）': f'{P0(rk["2005–15"][0])} vs {P0(rk["2005–15"][1])}／{P0(rk["2016–24"][0])} vs {P0(rk["2016–24"][1])}，差區間 {pp(ci[0, 1], 0)}～{pp(ci[1, 1], 0)} {"✓" if j2 else "✗"}',
                      '3 單調（Spearman）': f'{sp["2005–15"]:+.1f}／{sp["2016–24"]:+.1f} {"✓" if j3 else "✗"}', '4 月中第 10 日': '✓' if j4 else '✗'})
    out[1] = pd.DataFrame(judge).to_markdown(index=False) + f'\n\n對照：全市場（U）近高占比最低 1/5 vs 最高 1/5 的 60 日跌≥10%：2005–15 {P0(hr(ul & ex))} vs {P0(hr(uh & ex))}、2016–24 {P0(hr(ul & ~ex))} vs {P0(hr(uh & ~ex))}；20 日報酬差 {pp(mk[ul & ex].mean() - mk[uh & ex].mean())}／{pp(mk[ul & ~ex].mean() - mk[uh & ~ex].mean())}\n'
    main.curves = curves
    h = '；'.join(f"{j['股池']} " + ''.join('✓' if '✓' in j[k] else '✗' for k in list(j)[1:]) for j in judge)
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'報酬／風險／單調／月中：{h}')


if __name__ == '__main__':
    print(main()['summary'])
