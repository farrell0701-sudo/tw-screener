# M-493：市值前 50 大內 12−1 月動能前 10 檔（描述性）。判準見 registry_M.md M-493。
import sys, copy, glob
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]; ROOT = LAB.parent
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
CUT = pd.Timestamp('2024-11-24'); pp = lambda x: f'{x * 100:+.2f}'
SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–24/11': ('2016-01-01', '2024-11-24')}


def main():
    from data import Base
    import engine, full, tomllib
    import evalu as E, panel as PN
    B = Base(); spec = engine.load_spec('x_dh5'); spec = copy.deepcopy(spec); spec['costs']['slip'] = .0015
    X = full.FullSim(spec, B); dt = pd.DatetimeIndex(X.dates); T = int(dt.searchsorted(CUT, side='right')); N = X.N
    P = PN.load(['EMG']); assert len(P['dates']) == len(dt); EMG = np.asarray(P['EMG']); meta = P['meta']; assert list(meta.security_key.astype(str)) == [str(k) for k in B.keys]
    key = meta.security_key.astype(str).to_numpy(); ts = int(np.nonzero(key == '2330')[0][0]); assert (meta.stock_id.astype(str) == '2330').sum() == 1
    tr = P['index']['TAIEX_TR'].reindex(dt).ffill().to_numpy(float)
    D = (ROOT / tomllib.load(open(LAB / 'config.toml', 'rb'))['data']['twdata']).resolve()
    mv = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(D / 'staged/TaiwanStockMarketValue/*.parquet'))) if int(Path(f).stem) <= 2024]); mv['date'] = pd.to_datetime(mv.date); mv = mv[mv.date <= CUT]
    MV = mv.pivot_table(index='date', columns='stock_id', values='market_value', aggfunc='last').reindex(dt[:T]).ffill(limit=5).reindex(columns=meta.stock_id.astype(str)).to_numpy(float)
    rd = [t for t in X.rd if pd.Timestamp('2005-01-01') <= dt[t] and t + 1 < T]; per = [(t, u) for t, u in zip(rd[:-1], rd[1:])]; yr = np.array([dt[t].year for t, _ in per]); early = yr <= 2015
    C = X.Cf; ok = lambda t: X.V[t] & ~EMG[t] & np.isfinite(MV[t]) & (MV[t] > 0)
    L = {k: {} for k in ('Top10', 'Top5', '前50等權', '去台積 Top10', '去台積 Top5', '去台積 前50等權')}; Q = []; EC = []
    fwd = lambda t, u, j: np.where(X.OA[u + 1, j] > 0, X.OA[u + 1, j], C[u + 1, j]) / np.where(X.OA[t + 1, j] > 0, X.OA[t + 1, j], C[t, j]) - 1
    for t in rd:
        m = C[t - 21] / np.where(C[t - 252] > 0, C[t - 252], np.nan) - 1; g = ok(t) & np.isfinite(m) & (C[t - 21] > 0)
        for pre, h in (('', g), ('去台積 ', g & (np.arange(N) != ts))):
            j = np.nonzero(h)[0]; j = j[np.argsort(-MV[t, j])][:50]; o = j[np.argsort(-m[j])]; assert len(j) == 50
            L[pre + 'Top10'][t], L[pre + 'Top5'][t], L[pre + '前50等權'][t] = np.sort(o[:10]), np.sort(o[:5]), np.sort(j)
            if t != rd[-1]: r = fwd(t, rd[rd.index(t) + 1], o); Q.append((t, pre, *[r[i * 10:i * 10 + 10].mean() for i in range(5)]))
    for t, u in per: j = np.nonzero(ok(t))[0]; r = fwd(t, u, j); w = MV[t, j]; f = np.isfinite(r); EC.append((r[f].mean(), (r[f] * w[f]).sum() / w[f].sum()))
    ew, cw = np.array(EC).T; conc = cw > ew
    class S_(full.FullSim):
        def lists(self, t): return self.LL.get(t, np.array([], int))
    sim = S_(spec, B); i0 = int(dt.searchsorted(pd.Timestamp('2005-01-01'))); R = {}
    for k, v in L.items(): sim.LL = v; sim.MINN = 5 if 'Top5' in k else 10; R[k] = sim.path(0, 1000, end=str(CUT.date()), skip=0., offset=False)[0]
    ds = R['Top10'].index; R['報酬指數'] = pd.Series(np.r_[0, tr[1:] / tr[:-1] - 1], index=dt).loc[ds]
    def ser(k, n): z = np.load(LAB / 'results' / k / 'series.npz', allow_pickle=True); return pd.Series(z['values'][:, list(map(str, z['names'])).index(n)], index=pd.DatetimeIndex(z['dates'].astype('datetime64[D]'))).reindex(ds).fillna(0)
    R['X1'], R['T1'], R['T2'], R['定版合併'] = ser('M294', 'x_dh5_det'), ser('L163', 'V_A'), ser('L163', 'X_A'), ser('L163', 'merge_A')
    pr = {k: np.array([np.prod(1 + v.to_numpy()[t + 1 - i0:u + 1 - i0]) - 1 for t, u in per]) for k, v in R.items()}
    rng = np.random.default_rng(4); W = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(5000)])
    def ci(x, m=None):
        m = np.ones(len(x), bool) if m is None else m; y = yr[m] - 2005; a, c = np.bincount(y, x[m], 20), np.bincount(y, minlength=20); z = W @ a / np.maximum(W @ c, 1e-9); z = z[(W @ c) > 0]; return x[m].mean(), *np.percentile(z, [5, 95])
    s3 = lambda x, m=None: '{}（{}～{}）'.format(*map(pp, ci(x, m)))
    out = ['# M-493：市值前 50 大動能（2005-01～2024-11-24）\n', '']
    d1, d1a = pr['去台積 Top10'] - pr['去台積 前50等權'], pr['Top10'] - pr['前50等權']; x1, x1b, xx = (pr[k] - pr['報酬指數'] for k in ('Top10', '去台積 Top10', 'X1')); late = ~early
    a = ci(d1); c1 = a[0] >= .003 and d1[early].mean() > 0 and d1[late].mean() > 0 and a[1] > 0; c2 = x1[late & conc].mean() >= .005 and x1b[late & conc].mean() > 0; ck = lambda z: '✓' if z else '✗'
    out[1] = f'**{"兩項皆過" if c1 and c2 else "不通過，結案"}**\n\n- 判準 1（去台積電仍有效）{ck(c1)}：{s3(d1)} 點／期；兩段 {pp(d1[early].mean())}／{pp(d1[late].mean())}\n- 判準 2（補得上集中月）{ck(c2)}：2016–24 集中月 {int((late & conc).sum())} 期，Top10 對大盤 {s3(x1, late & conc)}；去台積電 {s3(x1b, late & conc)}；同期 X1 {s3(xx, late & conc)}\n'
    out += ['## 每期差（點，扣成本；90% 年區塊）', '| 比較 | 全期 | 2005–15 | 2016–24/11 |', '|---|---|---|---|'] + [f'| {n} | {s3(v)} | {s3(v, early)} | {s3(v, late)} |' for n, v in (('Top10 − 前50等權', d1a), ('Top5 − 前50等權', pr['Top5'] - pr['前50等權']), ('去台積 Top10 − 去台積前50', d1), ('去台積 Top5 − 去台積前50', pr['去台積 Top5'] - pr['去台積 前50等權']), ('Top10 − 大盤', x1), ('去台積 Top10 − 大盤', x1b), ('前50等權 − 大盤', pr['前50等權'] - pr['報酬指數']))]
    q = pd.DataFrame(Q, columns=['t', 'p', *range(5)]); out += ['\n## 五分位每期報酬（強→弱，未扣成本）']
    for pre in ('', '去台積 '):
        z = q[q.p == pre]; v = z[list(range(5))].to_numpy(); out.append(f'- {pre or "全部 "}：2005–15 ' + '／'.join(pp(k) for k in v[early].mean(0)) + '；2016–24 ' + '／'.join(pp(k) for k in v[late].mean(0)) + f'；強 − 弱 {s3(v[:, 0] - v[:, 4], early)}｜{s3(v[:, 0] - v[:, 4], late)}')
    out += ['\n## 月狀態：對大盤超額（點／期）', '| 策略 | 05–15 集中 | 05–15 廣 | 16–24 集中 | 16–24 廣 |', '|---|---|---|---|---|'] + [f'| {k} | ' + ' | '.join(s3(pr[k] - pr['報酬指數'], m) for m in (early & conc, early & ~conc, late & conc, late & ~conc)) + ' |' for k in ('Top10', 'Top5', '去台積 Top10', '前50等權', 'X1', 'T1', 'T2')] + [f'\n期數：{int((early & conc).sum())}／{int((early & ~conc).sum())}／{int((late & conc).sum())}／{int((late & ~conc).sum())}']
    # 混合：X1 與它各半，每期再平衡
    def mix(a, b):
        z = np.zeros(len(ds)); A, B_ = R[a].to_numpy(), R[b].to_numpy(); e = [0] + [t + 1 - i0 for t in rd] + [len(ds)]
        for s, f in zip(e[:-1], e[1:]):
            if f > s: c = .5 * np.cumprod(1 + A[s:f]) + .5 * np.cumprod(1 + B_[s:f]); z[s:f] = c / np.r_[1, c[:-1]] - 1
        return pd.Series(z, index=ds)
    M = {'X1＋Top10 各半': mix('X1', 'Top10'), 'X1＋去台積 Top10 各半': mix('X1', '去台積 Top10'), 'X1＋大盤各半': mix('X1', '報酬指數'), 'X1＋定版各半': mix('X1', '定版合併')}
    fm = lambda s: '{:+.1%}／{:.1%}／{:.2f}'.format(*E.met(s)[:3]); al = {**R, **M}
    out += ['\n## 績效（年化／最大回撤／Calmar，日資料）', '| | ' + ' | '.join(SG) + ' | 與 X1 日相關（兩段） |', '|---|---|---|---|'] + [f'| {k} | ' + ' | '.join(fm(s.loc[a_:b_]) for a_, b_ in SG.values()) + ' | ' + '／'.join(f'{s.loc[a_:b_].corr(R["X1"].loc[a_:b_]):.2f}' for a_, b_ in SG.values()) + ' |' for k, s in al.items()]
    ov = [len(np.intersect1d(L['Top10'][t], full.FullSim.lists(X, t))) for t in rd]; out += [f'\n- 與 X1 名單重疊：Top10 每期平均 {np.mean(ov):.1f} 檔；台積電入選 Top10 {np.mean([ts in L["Top10"][t] for t in rd if dt[t].year <= 2015]):.0%}／{np.mean([ts in L["Top10"][t] for t in rd if dt[t].year > 2015]):.0%}；每期換股 {np.mean([len(np.setdiff1d(L["Top10"][u], L["Top10"][t])) for t, u in per]):.1f} 檔']
    x = R['X1']; c = (1 + x).cumprod(); dd = c / c.cummax() - 1; cy = dd == 0; ep = []; st = None
    for i, v in enumerate(dd):
        if v == 0: st = i
        elif not ep or ep[-1][0] != st: ep.append([st, i, v])
        elif v < ep[-1][2]: ep[-1][1:] = [i, v]
    out.append('- X1 最深 5 段回撤（高點→低點）：' + '；'.join(f'{ds[a_].date()}→{ds[b_].date()} X1 {v:.0%}、Top10 {np.prod(1 + R["Top10"].iloc[a_ + 1:b_ + 1]) - 1:+.0%}、大盤 {np.prod(1 + R["報酬指數"].iloc[a_ + 1:b_ + 1]) - 1:+.0%}、定版 {np.prod(1 + R["定版合併"].iloc[a_ + 1:b_ + 1]) - 1:+.0%}' for a_, b_, v in sorted([e for e in ep if e[0] is not None], key=lambda e: e[2])[:5]))
    Y = pd.DataFrame({k: R[k].groupby(ds.year).apply(lambda s: np.prod(1 + s) - 1) for k in ('Top10', '去台積 Top10', '前50等權', '報酬指數', 'X1')}); out += ['\n## 逐年', (Y * 100).round(1).to_markdown()]
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'{"兩項皆過" if c1 and c2 else "不通過、結案"}：去台積電 Top10 − 前50等權 {pp(d1[early].mean())}／{pp(d1[late].mean())} 點／期；2016–24 集中月 Top10 對大盤 {pp(x1[late & conc].mean())}、去台積電 {pp(x1b[late & conc].mean())}')


if __name__ == '__main__': print(main()['summary'])
