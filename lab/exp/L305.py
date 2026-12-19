# L-305：X1 主候選「續抱緩衝」——已持有股只因 W%R（K1）／另放寬距高（K2）／另放寬營收（K3）掉出名單時不賣。判準見 registry_L.md L-305。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
import evalu as E

SEEDS = (1000, 2000, 3000); NP = 100; END = '2024-12-31'
SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24': ('2021-01-01', END)}
VAR = {'K1': (0.10, -0.05), 'K2': (0.10, -0.08), 'K3': (0.20, -0.05)}


class KeepAccount(full.Account):
    def __init__(self, sim, cash, skip, rng, keep):
        super().__init__(sim, cash, skip, rng); self.keep = keep; self.nkeep = []

    def step(self, i, s0):
        s = self.sim; t = i - 1
        if self.keep and t in s.RD and t >= s0 - 1:
            base = s.lists(t); held = np.nonzero(self.sh > 0)[0]; held = held[~np.isin(held, base)]
            q, dh = self.keep; r = s.PF[t]; jj = np.nonzero(s.U[t] & np.isfinite(r))[0]
            K = np.array([], int)
            if len(jj) > 50 and len(held):
                thr = np.quantile(r[jj], 1 - q); ok = s.U[t, held] & np.isfinite(r[held]) & (r[held] >= thr) & (s.DH[t, held] >= dh)
                K = held[ok]
            self.nkeep.append((s.dates[t], len(K), len(base)))
            orig = s.lists; s.lists = lambda tt, _b=base, _k=K, _o=orig: np.union1d(_b, _k) if tt == t else _o(tt)
            try: return super().step(i, s0)
            finally: del s.lists
        return super().step(i, s0)


def run(sim, keep, sb, end=END):
    out = []
    for p in range(NP):
        i0 = int(sim.dates.searchsorted(pd.Timestamp(sim.S['start']))); T = int(sim.dates.searchsorted(pd.Timestamp(end), side='right'))
        rng = np.random.default_rng(sb + p); s0 = i0 + p % 20
        A = KeepAccount(sim, 1.0, sim.SKIP, rng, keep); ret = np.zeros(T)
        for i in range(s0, T): ret[i] = A.step(i, s0)
        info = dict(buys=sum(1 for e in A.log if e[1] == '買' and e[5] == '換股'), nkeep=list(A.nkeep))
        out.append((pd.Series(ret[i0:T], index=sim.dates[i0:T]), info)); del A
    return out


def main():
    B = Base(); sim = full.FullSim(engine.load_spec('x_dh5'), B); sim.DH = np.asarray(B.get('DHC250'), np.float64)
    # 驗證：keep=None 與原版逐路徑相同
    a = sim.path(0, 1000, end=END)[0]; b = run(sim, None, 1000)[0][0]
    assert np.allclose(a.to_numpy(), b.to_numpy()), '續抱關閉時與原版不同'
    R = {'x_dh5': {sb: run(sim, None, sb) for sb in SEEDS}}
    for k, v in VAR.items(): R[k] = {sb: run(sim, v, sb) for sb in SEEDS}
    med = lambda PP, lo, hi: np.nanmedian(np.array([E.met(p.loc[lo:hi]) for p in PP]), axis=0)
    MA = {k: {g: med([x[0] for sb in SEEDS for x in R[k][sb]], lo, hi) for g, (lo, hi) in SG.items()} for k in R}
    MS = {k: {sb: {g: med([x[0] for x in R[k][sb]], lo, hi) for g, (lo, hi) in SG.items()} for sb in SEEDS} for k in R}
    L = ['# L-305：X1 主候選續抱緩衝（3 種子 × 100 路徑中位數；2005～2024-12）\n', '| 版本 | ' + ' | '.join(SG) + ' | 年買進筆數 | 平均持股 |', '|' + '---|' * (len(SG) + 3)]
    def turn(k):
        acc = [x[1] for sb in SEEDS for x in R[k][sb]]
        buys = np.mean([A['buys'] for A in acc]); yrs = 20
        return buys / yrs
    def hold(k):
        acc = [x[1] for x in R[k][1000]]
        return np.mean([np.mean([n + b for _, n, b in A['nkeep']]) for A in acc]) if k != 'x_dh5' else np.nan
    TN = {k: turn(k) for k in R}
    for k in R:
        L.append(f'| {k} | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*MA[k][g][:3]) for g in SG) + f' | {TN[k]:.0f} | {hold(k):.1f} |')
    L.append('\n格式：年化／最大回撤／Calmar。年買進筆數＝新建倉（「換股」買單）每年平均。')
    res = {}
    L += ['\n| 變體 | ΔCalmar 2005–15／2016–20／2021–24 | Δ回撤 2005–15 | 種子（2016–20 與 2021–24 皆正） | ①②③ |', '|---|---|---|---|---|']
    for k in VAR:
        dC = {g: MA[k][g][2] - MA['x_dh5'][g][2] for g in SG}
        c1 = dC['2016–20'] >= 0.15 and dC['2021–24'] >= 0.15; c2 = MA[k]['2005–15'][1] - MA['x_dh5']['2005–15'][1] >= -0.05
        sd = [all(MS[k][sb][g][2] - MS['x_dh5'][sb][g][2] > 0 for g in ('2016–20', '2021–24')) for sb in SEEDS]; c3 = sum(sd) >= 2
        res[k] = (c1, c2, c3, dC)
        L.append(f"| {k} | {'／'.join(f'{dC[g]:+.2f}' for g in SG)} | {MA[k]['2005–15'][1] - MA['x_dh5']['2005–15'][1]:+.1%} | {''.join('✓' if x else '✗' for x in sd)} | {'✓' if c1 else '✗'}{'✓' if c2 else '✗'}{'✓' if c3 else '✗'} |")
    c4 = all(res[k][3][g] >= 0 for k in ('K2', 'K3') for g in ('2016–20', '2021–24'))
    ok = all(res['K1'][:3]) and c4
    nd = (not res['K1'][0]) and res['K1'][1] and all(abs(res['K1'][3][g]) <= 0.15 for g in ('2016–20', '2021–24'))
    L.append(f'\n高原（K2、K3 兩段 ΔCalmar ≥ 0）：{"✓" if c4 else "✗"}')
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    pm = {k: E.path_mean([x[0] for sb in SEEDS for x in R[k][sb]]) for k in R}
    L += ['\n## 年度（路徑平均）', pd.DataFrame({k: yr(v) for k, v in pm.items()}).to_markdown(floatfmt='+.1%')]
    A1 = [x[1] for x in R['K1'][1000]]; kp = pd.DataFrame([(d_, n, b) for A in A1 for d_, n, b in A['nkeep']], columns=['d', 'k', 'b'])
    kp['y'] = pd.to_datetime(kp.d).dt.year; g = kp.groupby('y')[['k', 'b']].mean()
    L += ['\n## K1：每期續抱股數／原名單數（種子 1000 平均）', g.T.to_markdown(floatfmt='.1f')]
    head = ('K1 候選採用（L-186 結束後才可改；須獨立複核）' if ok else ('K1 無差別，依簡單原則不採用' if nd else 'K1 不採用')) + f"（ΔCalmar {res['K1'][3]['2016–20']:+.2f}／{res['K1'][3]['2021–24']:+.2f}；年買進 {TN['x_dh5']:.0f}→{TN['K1']:.0f}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=3)


if __name__ == '__main__':
    print(main()['summary'])
