# L-311B：L-311 的營收公布期限前視修正（只改名單日）。判準見 registry_L.md L-311B。
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import L311 as Q
LAB = Path(__file__).resolve().parents[1]; OLD = "A2 = {i: DAY(mi[i + 1].start_time + pd.Timedelta(days=9)) for i in allm}"
NEW = {'舊': OLD, 'A': "_f = lambda s: pd.Timestamp('2023-04-12') if s == pd.Timestamp('2023-04-01') else s + pd.Timedelta(days=9); A2 = {i: min(int(dt.searchsorted(_f(mi[i + 1].start_time), side='left')), len(dt) - 1) for i in allm}",
       'B': "_f = lambda s: pd.Timestamp('2023-04-12') if s == pd.Timestamp('2023-04-01') else s + pd.Timedelta(days=10); A2 = {i: min(int(dt.searchsorted(_f(mi[i + 1].start_time), side='left')), len(dt) - 1) for i in allm}"}
ENV = {}


def env(mode):
    if mode not in ENV:
        nd = LAB / 'workbench' / 'notes'; G = {'__file__': str(nd / 'rev_sp_decompose.py'), '__name__': 'l311b'}; s = (nd / 'rev_sp_decompose.py').read_text(encoding='utf-8'); assert s.count(OLD) == 1; exec(s[:s.index('def res(a, b)')].replace(OLD, NEW[mode]), G); ENV[mode] = G
    return ENV[mode]


def lists(mode, near=True, full=False):
    """定義同 L311.sp_lists，只換名單日。full=True 時回傳 {月索引: (a, 名單)}。"""
    G = env(mode); U, DH, dt, rk, A2, y1, S12, LS, GP, dls, qi = (G[k] for k in ('U', 'DH', 'dt', 'rk', 'A2', 'y1', 'S12', 'LS', 'GP', 'dls', 'qi')); S_ = G['FT']['年增驚喜']; T = int(dt.searchsorted(pd.Timestamp(Q.END), side='right')); o = {}; m = {}
    for i in G['allm']:
        a = A2[i]
        if dt[a] < pd.Timestamp('2006-12-15') or a + 1 >= T: continue
        j = np.nonzero(U[a] & np.isfinite(y1[i]))[0]; k = max([q for q in range(len(qi)) if dls[q] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); c = (rk(rk(LS[i, j]) + gp) > .67) & (rk(S_[i, j]) > .67)
        if near: c &= DH[a, j] >= -.05
        o[a] = j[c]; m[i] = (a, j[c])
    return m if full else (o, G['f_']('amt', n=20), G['d'], G['X'], dt)


def signal():
    P = lambda v: f'{v * 100:+.1f}'; rg = np.random.default_rng(3112); L = ['\n## 訊號層（贏同日股池，先同月平均再跨月；排除 2013～2014）', '| | 舊 50 日 | 新 A 50 日 | 舊 250 日 | 新 A 250 日 |', '|---|---|---|---|---|']; M = {(z, n): lists(z, n, True) for z in ('舊', 'A') for n in (False, True)}
    def ex(z, i, a, c, h):
        G = env(z); X, op = G['X'], G['op']; T = int(G['dt'].searchsorted(pd.Timestamp(Q.END), side='right'))
        if a + 1 + h >= T or not len(c): return np.nan
        b = lambda j: j[X.V[a + 1, j] & (X.OA[a + 1, j] > 0) & ~X.LU[a + 1, j] & ~X.OS[a + 1, j]]; u = b(np.nonzero(G['U'][a])[0]); u = u[par[u] == g_] if g_ is not None else u; j = b(c); j = j[par[j] == g_] if g_ is not None else j; f = lambda q: op(a + 1 + h, q) / op(a + 1, q) - 1
        return np.nanmean(f(j)) - np.nanmean(f(u)) if len(j) else np.nan
    par = np.asarray(env('A')['d'].parity); dt = env('A')['dt']
    for nm, n in (('SP 全部', False), ('SP 近高', True)):
        for gn, g_ in (('奇數', 1), ('偶數', 0)):
            r = []
            for h in (50, 250):
                for z in ('舊', 'A'):
                    v = pd.Series({i: ex(z, i, a, c, h) for i, (a, c) in M[z, n].items()}).dropna(); y = np.array([dt[M[z, n][i][0]].year for i in v.index]); k = ~np.isin(y, (2013, 2014)) & (y >= 2007); v, y = v.to_numpy()[k], y[k]; ys = np.unique(y); B = [np.concatenate([v[y == q] for q in rg.choice(ys, len(ys))]).mean() for _ in range(2000)]; r.append(f'{P(v.mean())}（{P(np.percentile(B, 5))}～{P(np.percentile(B, 95))}；{P(v[y <= 2015].mean())}／{P(v[y > 2015].mean())}）')
            L.append(f'| {nm} {gn} | {r[0]} | {r[1]} | {r[2]} | {r[3]} |')
    G = env('舊'); op = G['op']; pk = []
    for i, (a, c) in M['舊', True].items():
        a2 = M['A', True].get(i, (a, c))[0]
        if a2 > a and len(c) and dt[a].year not in (2013, 2014): u = np.nonzero(G['U'][a])[0]; f = lambda q: op(a2 + 1, q) / op(a + 1, q) - 1; new = set(M['A', True][i][1]); pk.append((np.nanmean(f(c)) - np.nanmean(f(u)), len(set(c) & new) / len(c), len(c), len(new), dt[a].year))
    pk = pd.DataFrame(pk, columns=['x', 'ov', 'n', 'n2', 'y']); L.append(f'\n- **偷看的部分**：受影響的 {len(pk)} 個月（有名單者），舊名單從舊買進日開盤到新買進日開盤，平均多贏股池 {P(pk.x.mean())} 點（2007–15 {P(pk.x[pk.y <= 2015].mean())}、2016–24 {P(pk.x[pk.y > 2015].mean())}；{(pk.x > 0).mean():.0%} 的月份為正）；舊名單中 {pk.ov.mean():.0%} 仍在新名單；平均檔數 {pk.n.mean():.1f}→{pk.n2.mean():.1f}')
    return '\n'.join(L)


def main():
    A2o, A2a = env('舊')['A2'], env('A')['A2']; dt = env('A')['dt']; assert all(A2a[i] >= A2o[i] for i in A2o) and all(dt[A2a[i]].day >= 10 or A2a[i] == len(dt) - 1 for i in A2a)
    chk = Q.sp_lists()[0]; me = lists('舊')[0]; assert chk.keys() == me.keys() and all(np.array_equal(chk[k], me[k]) for k in chk), '舊名單無法重現 L-311'
    out = {}
    for z in ('A', 'B'): Q.SIM.clear(); Q.sp_lists = lambda z=z: lists(z); out[z] = Q.main(Q.NP)
    s = out['A']['summary'].replace('# L-311：', '# L-311B（名單日修正，主版本 A）：', 1) + signal(); b = out['B']['summary'].split('\n'); s += '\n\n## 敏感度 B：名單日和 X1 同一天（不判）\n' + '\n'.join(x for x in b if x[:2] in ('**', '1.', '2.', '3.', '4.', '5.') or x.startswith(('| | 2007', '|---', '| SP |', '| X1 |', '| 各半 |', '| 大盤 |')))
    return dict(summary=s + '\n', n_variants=0, headline='前視修正後 ' + out['A']['headline'])


if __name__ == '__main__': print(main()['summary'])
