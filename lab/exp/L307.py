# L-307：X1 主候選——換股日已賺 ≥ g 且離高 ≤5% 的持股，掉出名單也再抱一期。判準見 registry_L.md L-307。
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
import evalu as E

SEEDS = (1000, 2000, 3000); NP = 100; END = '2024-12-31'; VAR = {'x_dh5': None, 'G20': .20, 'G10': .10, 'G30': .30}
SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–24': ('2016-01-01', END), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24': ('2021-01-01', END)}
SIM = {}


class Sim(full.FullSim):
    par = None; ext = None
    def lists(self, t):
        c = super().lists(t)
        if self.par is not None: c = c[self.parity[c] == self.par]
        return np.union1d(c, self.ext[1]) if self.ext is not None and self.ext[0] == t else c


class Keep(full.Account):
    def __init__(self, sim, cash, skip, rng, g): super().__init__(sim, cash, skip, rng); self.g = g; self.ent = np.full(sim.N, np.nan); self.nk = []
    def _buy(self, i, j, amt, why):
        new = not self.sh[j] > 0; super()._buy(i, j, amt, why)
        if new and self.sh[j] > 0: self.ent[j] = self.sim.OA[i, j]
    def step(self, i, s0):
        s = self.sim; t = i - 1; s.ext = None
        if self.g is not None and t in s.RD and t >= s0 - 1:
            b = s.lists(t); h = np.nonzero(self.sh > 0)[0]; h = h[~np.isin(h, b)]
            k = h[s.V[t, h] & (s.DH[t, h] >= -.05) & (s.Cf[t, h] / self.ent[h] - 1 >= self.g)]; self.nk.append((t, len(k), len(b))); s.ext = (t, k)
        try: return super().step(i, s0)
        finally: s.ext = None


def one(a):
    par, g, sb, p, skip, off = a; s = SIM['s']; s.par = par; s.MINN = 10 if par is None else 5
    i0 = int(s.dates.searchsorted(pd.Timestamp(s.S['start']))); T = int(s.dates.searchsorted(pd.Timestamp(END), side='right')); s0 = i0 + (p % 20 if off else 0)
    A = Keep(s, 1.0, s.SKIP if skip is None else skip, np.random.default_rng(sb + p), g); r = np.zeros(T)
    for i in range(s0, T): r[i] = A.step(i, s0)
    return r[i0:T], A.nk


def extra(par, g=.20):
    """多抱的月次：不略過、逐檔追蹤；報酬＝換股隔日開盤 → 下次換股隔日開盤。"""
    s = SIM['s']; s.par = par; d0 = s.B; rd = [t for t in s.rd if s.dates[t] >= pd.Timestamp('2005-01-01') and s.dates[t] <= pd.Timestamp(END)]; pos = {}; o = []
    px = np.where(s.OA > 0, s.OA, np.nan)
    for t, u in zip(rd[:-1], rd[1:]):
        L = s.lists(t); f = lambda j: (s.OA[u + 1, j] if s.OA[u + 1, j] > 0 else s.Cf[u + 1, j]) / (s.OA[t + 1, j] if s.OA[t + 1, j] > 0 else s.Cf[t, j]) - 1
        ok = [j for j in L if s.V[t + 1, j] and s.OA[t + 1, j] > 0 and not s.LU[t + 1, j]]; m = np.mean([f(j) for j in ok]) if ok else np.nan
        for j in list(pos):
            if j in L: continue
            if s.V[t, j] and s.DH[t, j] >= -.05 and s.Cf[t, j] / pos[j] - 1 >= g: o.append((s.dates[t].year, f(j), m, j))
            else: del pos[j]
        for j in ok: pos.setdefault(j, s.OA[t + 1, j])
    return pd.DataFrame(o, columns=['yr', 'r', 'm', 'j'])


def main(pars=(0, 1, None), np_=NP, seeds=SEEDS):
    B = Base(); s = Sim(engine.load_spec('x_dh5'), B); s.DH = np.asarray(B.get('DHC250'), np.float64)
    import wb, io, contextlib
    wb.plt = None
    with contextlib.redirect_stdout(io.StringIO()): wb.init()
    assert list(wb._d().keys) == list(B.keys); s.parity = np.asarray(wb._d().parity); SIM['s'] = s
    a = full.FullSim(engine.load_spec('x_dh5'), B).path(0, 1000, end=END)[0].to_numpy(); assert np.allclose(a, one((None, None, 1000, 0, None, True))[0]), '關閉續抱時與原版不同'
    ds = s.dates[int(s.dates.searchsorted(pd.Timestamp(s.S['start']))):int(s.dates.searchsorted(pd.Timestamp(END), side='right'))]
    J = [(par, g, sb, p, None, True) for par in pars for g in VAR.values() for sb in seeds for p in range(np_)] + [(par, g, 1000, 0, 0., False) for par in pars for g in VAR.values()]
    import types; sys.modules.setdefault(__name__, types.ModuleType(__name__)).one = one          # run.py 載入時未註冊模組，平行執行需要
    with Pool(2) as po: R = dict(zip(J, po.imap(one, J, chunksize=10)))
    ser = lambda r: pd.Series(r, index=ds); met = lambda P, g: np.nanmedian(np.array([E.met(ser(r).loc[SG[g][0]:SG[g][1]]) for r in P]), axis=0)
    PP = lambda par, g, sbs=seeds: [R[(par, g, sb, p, None, True)][0] for sb in sbs for p in range(np_)]
    rng = np.random.default_rng(4); W = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(5000)]) / 20; yy = np.asarray(ds.year) - 2005
    NM = {0: '偶數（確認）', 1: '奇數（對照）', None: '全部代碼'}; out = ['']; M = {}; D = {}; X = {}
    for par in pars:
        out += [f'\n## {NM[par]}（年化／最大回撤／Calmar）', '| 版本 | ' + ' | '.join(SG) + ' | 平均續抱檔數 | 每年差（點） | P(>0) | 不略過單一路徑 2005–15｜2016–24 |', '|' + '---|' * (len(SG) + 5)]
        m0 = np.mean(PP(par, None), 0)
        for k, g in VAR.items():
            M[par, k] = {q: met(PP(par, g), q) for q in SG}; v = np.mean(PP(par, g), 0); dy = np.bincount(yy, v - m0, 20); D[par, k] = (dy, (W @ dy > 0).mean()); nk = np.mean([x[1] for sb in seeds for p in range(np_) for x in R[(par, g, sb, p, None, True)][1]]) if g else 0
            z = R[(par, g, 1000, 0, 0., False)][0]; f = lambda x: '{:+.1%}／{:.1%}／{:.2f}'.format(*x[:3])
            out.append(f'| {k} | ' + ' | '.join(f(M[par, k][q]) for q in SG) + f' | {nk:.2f} | {dy.mean() * 100:+.2f} | {D[par, k][1]:.0%} | {f(met([z], "2005–15"))}｜{f(met([z], "2016–24"))} |')
        x = extra(par); x['e'] = x.r - x.m; x = x.dropna(); X[par] = x; q = x.yr <= 2015; a_, c_ = np.bincount(x.yr - 2005, x.e, 20), np.bincount(x.yr - 2005, minlength=20); z = W @ a_ / np.maximum(W @ c_, 1e-9); lo, hi = np.percentile(z, [5, 95]) * 100
        out.append(f'\n- 多抱的月次（不略過）{len(x)} 個、{x.j.nunique()} 檔：平均 {x.r.mean() * 100:+.2f}%、同月名單 {x.m.mean() * 100:+.2f}% → 差 {x.e.mean() * 100:+.2f} 點（90% {lo:+.2f}～{hi:+.2f}；{x.e[q].mean() * 100:+.2f}／{x.e[~q].mean() * 100:+.2f}）；中位差 {x.e.median() * 100:+.2f}；去掉最好 10 個 {x.e.sort_values().iloc[:-10].mean() * 100:+.2f}；≤−15% {(x.r <= -.15).mean():.0%}（≥+20% {(x.r >= .2).mean():.0%}）')
        out.append('- G20 逐年差（點）：' + '、'.join(f'{y} {v * 100:+.1f}' for y, v in zip(range(2005, 2025), D[par, 'G20'][0])))
    if 0 not in pars or None not in pars: return dict(summary='\n'.join(out), headline='試跑', n_variants=0)
    dC = lambda par, k, q: M[par, k][q][2] - M[par, 'x_dh5'][q][2]; dd = lambda par, q: M[par, 'G20'][q][1] - M[par, 'x_dh5'][q][1]; e = X[0].e; y1 = X[0].yr <= 2015
    c = [e.mean() >= .01 and e[y1].mean() > 0 and e[~y1].mean() > 0, dC(0, 'G20', '2005–15') > 0 and dC(0, 'G20', '2016–24') > 0, D[0, 'G20'][0].mean() > 0 and D[0, 'G20'][1] >= .8, dd(0, '2005–15') >= -.03 and dd(0, '2016–24') >= -.03]
    TS = ('2016–20', '2021–24'); sd = [all(met(PP(None, .2, (sb,)), q)[2] > met(PP(None, None, (sb,)), q)[2] for q in TS) for sb in seeds]
    c += [all(dC(None, 'G20', q) >= .15 for q in TS), dd(None, '2005–15') >= -.05, sum(sd) >= 2, all(dC(None, k, q) >= 0 for k in ('G10', 'G30') for q in TS)]
    ok = lambda z: '✓' if z else '✗'; g1, g2 = all(c[:4]), all(c[4:]); hd = ('第一關通過、' + ('第二關通過（L-186 後才可改；須獨立複核）' if g2 else '第二關不通過，不採用')) if g1 else '第一關不通過，結案'
    out[0] = f'# L-307：X1 續抱「已賺 ≥20% 且仍貼高」的持股\n\n**{hd}**\n\n第一關（偶數）①②③④：{"".join(map(ok, c[:4]))}｜第二關（全部）⑤⑥⑦⑧：{"".join(map(ok, c[4:]))}\n\nΔCalmar 偶數 {dC(0, "G20", "2005–15"):+.2f}／{dC(0, "G20", "2016–24"):+.2f}；全部 2005–15／2016–20／2021–24 ' + '／'.join(f'{dC(None, "G20", q):+.2f}' for q in ('2005–15', *TS)) + '；種子 ' + ''.join(map(ok, sd))
    return dict(summary='\n'.join(out) + '\n', n_variants=3, headline=f'{hd}：偶數多抱月次差 {e.mean() * 100:+.2f} 點、ΔCalmar {dC(0, "G20", "2005–15"):+.2f}／{dC(0, "G20", "2016–24"):+.2f}')


if __name__ == '__main__': print(main()['summary'])
