# M-296：用 X 線實際變體估試驗間 Sharpe 標準差，重算主候選 DSR。描述性。
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E

EXCL = ('新基準', '合併', 'X1+X', 'X60+V40', 'merge')


def sharpe(r): r = pd.Series(r).dropna(); return r.mean() / r.std() * np.sqrt(252)


def main():
    rows = []; seen = set()
    for f in sorted(glob.glob(str(LAB / 'results' / 'L1[67][0-9]' / 'series.npz'))):
        eid = Path(f).parent.name; z = np.load(f, allow_pickle=True)
        if not ('L165' <= eid <= 'L176'): continue
        d = pd.to_datetime(z['dates'], unit='D') if np.issubdtype(z['dates'].dtype, np.number) else pd.to_datetime(z['dates'])
        V = z['values'] if z['values'].ndim == 2 else z['values'][:, None]
        for k, nm in enumerate(z['names']):
            nm = str(nm)
            if any(x in nm for x in EXCL): continue
            r = pd.Series(V[:, k], index=d)
            key = round(float(r.sum()), 8)
            if key in seen: continue
            seen.add(key)
            rows.append(dict(實驗=eid, 變體=nm, Sharpe_0524=sharpe(r.loc['2005':'2024']), Sharpe_1624=sharpe(r.loc['2016':'2024'])))
    T = pd.DataFrame(rows); sd = T.Sharpe_0524.std(); sd2 = T.Sharpe_1624.std()
    B = Base(); S = engine.load_spec('x_dh5'); sim = full.FullSim(S, B)
    R = pd.concat([sim.path(p, sb, start='2005-01-01', end='2026-11-13')[0] for sb in (1000, 2000, 3000) for p in range(100)], axis=1).fillna(0)
    m = R.mean(axis=1); sr = sharpe(m)
    D = [{'N': n, **{lab: float(E.dsr(m, n, s ** 2 / 252)) for lab, s in (('實估 SD（2005–24）', sd), ('實估 SD（2016–24）', sd2), ('實估 SD×2', 2 * sd), ('假設 0.5', 0.5))}} for n in (60, 133, 300, 802)]
    L = ['# M-296：X 線實際變體的 Sharpe 標準差與 DSR\n',
         f'**結論：X 線 {len(T)} 個變體的年化 Sharpe 標準差 {sd:.3f}（2005–24）／{sd2:.3f}（2016–24）；主候選 Sharpe {sr:.2f}。**\n',
         '| 實驗 | 變體 | Sharpe 2005–24 | Sharpe 2016–24 |', '|---|---|---|---|']
    L += [f"| {r.實驗} | {r.變體} | {r.Sharpe_0524:.2f} | {r.Sharpe_1624:.2f} |" for r in T.itertuples()]
    L.append('\n## DSR（主候選 300 路徑平均日報酬 2005–2026-11-13）\n| N | ' + ' | '.join(D[0].keys() - {'N'} if False else [k for k in D[0] if k != 'N']) + ' |\n|' + '---|' * len(D[0]))
    for r in D: L.append(f"| {r['N']} | " + ' | '.join(f'{v:.3f}' for k, v in r.items() if k != 'N') + ' |')
    head = f"X 線變體 Sharpe 標準差 {sd:.3f}；N=802 時 DSR {D[3]['實估 SD（2005–24）']:.3f}、SD×2 {D[3]['實估 SD×2']:.3f}"
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
