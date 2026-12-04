# L-188：X 主候選＋每次換股已實現獲利的 1/10 買 0050 永久持有。
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from L165 import SEEDS, NP, seg

SEGS = ['2005–15', '2016–20', '2021–24', '2016–24']
TDATA = LAB.parents[1] / 'tw-data-v1.1.1'


def load_0050(d):
    fs = sorted(glob.glob(str(TDATA / 'derived' / 'price_adj' / '*.parquet')))
    x = pd.concat([pd.read_parquet(f, columns=['stock_id', 'date', 'open', 'close', 'af']).query("stock_id == '0050'") for f in fs])
    x['date'] = pd.to_datetime(x['date']); x = x.set_index('date').sort_index()
    o = (x.open * x.af).where(x.open > 0); c = (x.close * x.af).where(x.close > 0)
    return o.reindex(d).to_numpy(), c.reindex(d).ffill().to_numpy()


class Acc50(full.Account):
    O50 = C50 = None; ON = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.u50 = 0.0; self.put = 0.0; self.n0 = 0; self.i = 0; self.reb = False

    def _withdraw(self, i):
        super()._withdraw(i)
        if not (self.ON and self.reb): return
        pnl = sum(g - c for (_, _, g, c, why) in self.real[self.n0:] if why == '換股')
        o = self.O50[i]
        if pnl > 0 and o > 0:
            amt = min(pnl / 10, max(self.cash, 0.0))
            if amt > 0:
                s = self.sim; self.u50 += amt * (1 - s.FEE) / (o * (1 + s.SLIP)); self.cash -= amt; self.put += amt

    def step(self, i, s0):
        self.n0 = len(self.real); t = i - 1; self.reb = (t in self.sim.RD and t >= s0 - 1)
        v0 = self.u50 * self.C50[i - 1] if i > 0 else 0.0; eq0 = self.eqp + v0
        super().step(i, s0)
        v1 = self.u50 * self.C50[i]; eq1 = self.eqp + v1
        r = eq1 / eq0 - 1 if eq0 > 0 else 0.0
        self.hist.append((i, v1 / eq1 if eq1 > 0 else 0.0)) if hasattr(self, 'hist') else setattr(self, 'hist', [(i, v1 / eq1 if eq1 > 0 else 0.0)])
        return r


def runpaths(sim, on):
    Acc50.ON = on; full.Account_orig = getattr(full, 'Account_orig', full.Account); full.Account = Acc50
    P, A = [], []
    try:
        for sb in SEEDS:
            for p in range(NP):
                r, a = sim.path(p, sb, end='2024-12-31'); P.append(r); A.append(a)
    finally:
        full.Account = full.Account_orig
    return P, A


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); trp = pd.Series(B.get('TAIEX_TR_RET'), index=d)
    Acc50.O50, Acc50.C50 = load_0050(d)
    S = dict(engine.load_spec('x_dh5')); S['costs'] = dict(S['costs'], slip=0.0015); sim = full.FullSim(S, B)
    P0, _ = runpaths(sim, False); P1, A1 = runpaths(sim, True)
    T0, T1 = seg(P0, trp.loc[:'2024-12-31']), seg(P1, trp.loc[:'2024-12-31'])
    r50 = pd.Series(Acc50.C50, index=d).pct_change().loc['2005-01-01':'2024-12-31'].fillna(0)
    L = ['# L-188：X 主候選＋獲利 1/10 定投 0050（3 組種子 × 100 路徑中位數，滑價 0.15%，2005-01～2024-12）\n',
         '| 版本 | ' + ' | '.join(SEGS) + ' |', '|' + '---|' * (len(SEGS) + 1)]
    fm = lambda t, s: f"{t.loc[s, '年化']:+.1%}／{t.loc[s, '回撤']:.1%}／{t.loc[s, 'Calmar']:.2f}"
    L.append('| X 主候選 | ' + ' | '.join(fm(T0, s) for s in SEGS) + ' |'); L.append('| ＋ 0050 定投 | ' + ' | '.join(fm(T1, s) for s in SEGS) + ' |')
    L.append('| 0050 買進持有 | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*E.met(r50.loc[a:b])[:3]) for a, b in
                                         (('2005', '2015'), ('2016', '2020'), ('2021', '2024'), ('2016', '2024'))) + ' |')
    dC = {s: T1.loc[s, 'Calmar'] - T0.loc[s, 'Calmar'] for s in SEGS}
    L.append('| Δ Calmar | ' + ' | '.join(f'{dC[s]:+.2f}' for s in SEGS) + ' |')
    seeds = []
    for k in range(len(SEEDS)):
        sl = slice(k * NP, (k + 1) * NP); a, b = seg(P1[sl], trp.loc[:'2024-12-31']), seg(P0[sl], trp.loc[:'2024-12-31'])
        seeds.append({s: a.loc[s, 'Calmar'] - b.loc[s, 'Calmar'] for s in ('2016–20', '2021–24', '2005–15')})
    L.append('\n各種子 Δ Calmar（2016–20／2021–24／2005–15）：' + '；'.join('／'.join(f'{x[s]:+.2f}' for s in ('2016–20', '2021–24', '2005–15')) for x in seeds))
    c1 = dC['2016–20'] >= 0.15 and dC['2021–24'] >= 0.15 and all(x['2016–20'] > 0 and x['2021–24'] > 0 for x in seeds)
    c2 = dC['2005–15'] >= -0.15 and T1.loc['2005–15', '回撤'] >= T0.loc['2005–15', '回撤']
    ok = c1 and c2
    sh = pd.DataFrame([dict(a.hist) for a in A1]).T; sh.index = d[sh.index]
    pts = {y: float(np.nanmedian(sh.loc[:f'{y}-12-31'].iloc[-1])) for y in (2010, 2015, 2020, 2024)}
    put = np.median([a.put for a in A1])
    L.append(f'\n0050 占總資產（年底中位數）：' + '、'.join(f'{y} {v:.1%}' for y, v in pts.items()) + f'；每路徑累計撥入 0050 約起始資金的 {put:.2f} 倍（中位數）')
    head = f"{'通過' if ok else '不通過'}：Δ Calmar 2005–15 {dC['2005–15']:+.2f}、2016–20 {dC['2016–20']:+.2f}、2021–24 {dC['2021–24']:+.2f}"
    L.insert(1, f'**{head}**\n')
    m0, m1 = E.path_mean(P0), E.path_mean(P1)
    cv = pd.DataFrame({'X': (1 + m0).cumprod(), 'X+0050': (1 + m1).cumprod(), '0050': (1 + r50.reindex(m0.index).fillna(0)).cumprod(),
                       'share': sh.median(axis=1).reindex(m0.index)}).resample('ME').last()
    (LAB / 'cache' / 'L188').mkdir(parents=True, exist_ok=True); cv.to_json(LAB / 'cache' / 'L188' / 'curve.json', date_format='iso')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=1)


if __name__ == '__main__':
    print(main()['summary'])
