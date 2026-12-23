# M-492：T2 候選依 5 因子分數（排除 X1 名單）排序 vs 原排名，含 T2 實際出場。判準見 registry_M.md。
import sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd
from data import Base
import engine, full, M122
from L123 import daily_from_monthly
from rank import RankSim

END = pd.Timestamp('2024-08-31'); K = 3


def build():
    B = Base(); d = pd.DatetimeIndex(B.dates); s = RankSim(engine.load_spec('x1'), B); xh = full.FullSim(engine.load_spec('x_dh5'), B)
    CAP = int(np.searchsorted(d, pd.Timestamp('2024-11-24'), 'right')) - 1
    g = lambda k, t=np.float64: np.asarray(B.get(k), t)
    U = g('U', bool); R4, DH, B4 = g('R4M'), g('DHC250'), g('B4'); V = np.asarray(B.F['VALID'], bool)
    Q5 = M122.fin_factors(d)['Q5 毛利率創高']; Q5 = np.asarray(daily_from_monthly(Q5, B.dates, B.keys), np.float64)
    C = np.where(V, np.asarray(B.F['CA'], np.float64), np.nan)
    e = lambda n: pd.DataFrame(C).ewm(span=n, adjust=False).mean().to_numpy()
    with np.errstate(all='ignore'): SP = np.where(np.cumsum(V, 0) >= 200, (e(12) / e(200) - 1) * 100, np.nan)
    AP = np.asarray(s.ATRP, np.float64) * 100
    SI = np.digitize(np.nan_to_num(SP, nan=-99), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP, nan=99), [1.80, 2.50, 3.24, 4.26])
    ST = np.zeros(C.shape, bool)
    for a, b in {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}: ST |= (SI == a) & (AI == b)
    Ov = np.asarray(s.Ov, np.float64); Of = pd.DataFrame(Ov).ffill().to_numpy()
    par = pd.to_numeric(pd.Series(np.asarray(B.keys).astype(str)).str.extract(r'^(\d+)')[0], errors='coerce').fillna(0).astype(int).to_numpy() % 2
    f50 = lambda t: np.where(np.isfinite(Ov[t + 1]) & (Ov[t + 1] > 0), Of[min(t + 51, CAP)] / Of[t + 1] - 1, np.nan)
    rd = np.array(xh.rd); wk = pd.Series(np.arange(len(d)), index=d); wk = wk[(d >= '2005-01-01') & (d <= END)]
    days = [int(t) for t in wk.groupby(wk.index.to_period('W')).min() if not s.block[t]]
    return dict(B=B, d=d, s=s, xh=xh, CAP=CAP, U=U, R4=R4, DH=DH, B4=B4, Q5=Q5, ST=ST, par=par, f50=f50, rd=rd, days=days)


def trade(s, t, j, CAP, cache):
    """訊號日 t → t+1 開盤買，依 T2 出場規則；回傳（淨報酬, 持有日）；買不到回 None。規則同 rank.py path。"""
    if (t, j) in cache: return cache[(t, j)]
    r = None; t0 = t + 1
    if s._buyable(t0, j):
        px = s.Ov[t0, j] * (1 + s.SLIP); sh = (1 - s.FEE) / px; p = dict(sh=sh, t0=t0, px=px, own=1.0, E=1.0, st=False); s._init(p, t0, j, None); sell = False
        for u in range(t0, CAP + 1):
            if sell and s._sellable(u, j): r = (sh * s._sellpx(u, j) * (1 - s.FEE - s.TAX) - 1, u - t0); break
            if s.LAST[j] == u: r = (sh * s.CA[u, j] * (1 - s.SLIP) * (1 - s.FEE - s.TAX) - 1, u - t0); break
            if not s.VALID[u, j]:
                if s._exit(p, u, j, None, True): sell = True
                continue
            cc = s.CA[u, j]
            if np.isnan(cc): continue
            p['hi'] = max(p['hi'], cc)
            if s._exit(p, u, j, cc, False): sell = True
        if r is None: r = (sh * s.Cf[CAP, j] * (1 - s.SLIP) * (1 - s.FEE - s.TAX) - 1, CAP - t0)
    cache[(t, j)] = r; return r


def sample(X, par):
    s, d = X['s'], X['d']; cache = {}; rows = []
    for t in X['days']:
        f = X['f50'](t); u = X['U'][t]; bm = np.nanmean(f[u])
        cand = np.nonzero(np.isfinite(s.RK[t]) & (X['par'] == par) & np.isfinite(f))[0]
        cand = np.array([j for j in cand if s._buyable(t + 1, j)], int)
        if len(cand) < 8: continue
        i = np.searchsorted(X['rd'], t, 'right') - 1; xl = set(X['xh'].lists(X['rd'][i])) if i >= 0 else set()
        r4 = X['R4'][t]; cut = np.nanquantile(r4[u], .9) if np.isfinite(r4[u]).any() else np.inf
        with np.errstate(all='ignore'):
            sc = (r4[cand] >= cut).astype(int) + (X['DH'][t, cand] >= -.05) + X['ST'][t, cand] + (X['B4'][t, cand] < 0) + (X['Q5'][t, cand] > 0)
        rk = s.RK[t, cand]; nx = np.array([j not in xl for j in cand]); a = np.arange(len(cand))
        o = a[np.argsort(rk, kind='stable')]; ox = [k for k in o if nx[k]]; of = [k for k in np.lexsort((rk, -sc)) if nx[k]]
        pk = {'T2': list(o[:K]), 'T2x': ox[:K], 'F5x': of[:K], 'ALL': list(a)}
        if len(of) < K: continue
        for nm, ks in pk.items():
            js = cand[ks]; tr = [z for z in (trade(s, t, j, X['CAP'], cache) for j in js) if z]
            rows.append(dict(t=t, yr=d[t].year, ver=nm, x50=np.mean(f[js] - bm), net=np.mean([z[0] for z in tr]), hold=np.mean([z[1] for z in tr]),
                             lt=np.mean(f[js] - .0077 <= -.2), rt=np.mean(f[js] - .0077 >= .3), score=np.mean(sc[ks]), ov=len(set(js) & set(cand[pk['T2']])) / K, n=len(cand)))
    return pd.DataFrame(rows)


def summ(D):
    P = D.pivot(index='t', columns='ver'); yr = D.groupby('t').yr.first(); a = yr <= 2015; rng = np.random.default_rng(492); ys = yr.unique(); R = {}
    for ref in ('T2', 'T2x', 'ALL'):
        for m in ('x50', 'net', 'lt', 'rt'):
            z = P[m]['F5x'] - P[m][ref]; by = {y: z[yr == y].to_numpy() for y in ys}
            bs = [np.concatenate([by[y] for y in rng.choice(ys, len(ys))]).mean() for _ in range(2000)]
            R[(ref, m)] = (z.mean(), z[a].mean(), z[~a].mean(), np.quantile(bs, .025), np.quantile(bs, .975))
    for ref in ('T2', 'T2x'):
        z = P['net'][ref] - P['net']['ALL']; R[(ref + '−隨機', 'net')] = (z.mean(), z[a].mean(), z[~a].mean(), np.nan, np.nan)
        z = P['x50'][ref] - P['x50']['ALL']; R[(ref + '−隨機', 'x50')] = (z.mean(), z[a].mean(), z[~a].mean(), np.nan, np.nan)
    lv = D.groupby('ver')[['x50', 'net', 'hold', 'lt', 'rt', 'score', 'ov']].mean(); lv['bp'] = D.groupby('ver').net.sum() / D.groupby('ver').hold.sum() * 1e4
    return R, lv.loc[['T2', 'T2x', 'F5x', 'ALL']], P.shape[0], D.n.mean()


def fmt(R, lv, n, nc, nm):
    L = [f'\n## {nm}（{n} 個取樣週、每週候選平均 {nc:.0f} 檔）', '| 版本 | 50 日超額 | 含出場每筆淨 | 持有日 | 每持有日 bp | 左尾 | 右尾 | 平均分數 | 與原排名重疊 |', '|---|---|---|---|---|---|---|---|---|']
    N = {'T2': 'T2 原排名前 3', 'T2x': 'T2 原排名（排除 X1）', 'F5x': '5 因子（排除 X1）', 'ALL': '同日候選平均（隨機）'}
    for v, r in lv.iterrows(): L.append(f'| {N[v]} | {r.x50:+.2%} | {r.net:+.2%} | {r.hold:.0f} | {r.bp:.1f} | {r["lt"]:.1%} | {r["rt"]:.1%} | {r.score:.2f} | {r.ov:.0%} |')
    L += ['\n| 差 | 全期 | 2005–15 | 2016–24 | 年區塊 95% |', '|---|---|---|---|---|']
    M = {'x50': '50 日超額', 'net': '含出場淨', 'lt': '左尾', 'rt': '右尾'}
    for (ref, m), v in R.items():
        L.append(f'| {ref if "隨機" in ref else "5 因子 − " + N[ref]}：{M[m]} | {v[0]:+.2%} | {v[1]:+.2%} | {v[2]:+.2%} | ' + ('—' if np.isnan(v[3]) else f'{v[3]:+.2%}～{v[4]:+.2%}') + ' |')
    return L


def verify(X):
    """自我核對：逐筆模擬必須重現引擎 path(0) 的交易報酬。"""
    s, d = X['s'], X['d']; kx = {c: i for i, c in enumerate(s.codes)}; bad = n = 0
    for c, d0, d1, w, ret, hold, why, st, lk in [z for p_ in range(3) for z in s.path(p_)[1]]:
        if d1 >= pd.Timestamp('2024-11-20') or why in ('期末未平倉', '下市回收'): continue
        r = trade(s, d.get_loc(d0) - 1, kx[c], X['CAP'], {}); n += 1; bad += (r is None) or abs(r[0] - ret) > 1e-6 or r[1] != hold
    assert n > 500 and bad == 0, f'逐筆核對不符 {bad}/{n}'
    return n


def main():
    X = build(); n = verify(X); L = ['# M-492 T2 候選改依 5 因子分數排序（排除 X1 名單），含 T2 實際出場\n', f'自我核對：逐筆模擬重現引擎 3 條路徑 {n} 筆交易，全部一致。']
    O = summ(sample(X, 1)); L += fmt(*O, '奇數（探索）'); R = O[0]
    nom = R[('T2', 'x50')][0] >= .01 and min(R[('T2', 'x50')][1:3]) > 0 and min(R[('T2', 'net')][1:3]) > 0
    if not nom: head = 'M-492 奇數不提名 → 結案（未看偶數）'
    else:
        E = summ(sample(X, 0)); L += fmt(*E, '偶數（確認）'); R, lv = E[0], E[1]; x, z = R[('T2', 'x50')], R[('T2', 'net')]
        c = [x[0] >= .01 and min(x[1:3]) > 0 and x[3] > 0, z[0] >= .005 and min(z[1:3]) > 0, R[('T2', 'lt')][0] <= .005, lv.bp['F5x'] >= lv.bp['T2']]
        head = f"M-492 {'通過' if all(c) else '不通過'} " + ''.join('✓' if k else '✗' for k in c)
    L.insert(1, f'**{head}**\n'); return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)
