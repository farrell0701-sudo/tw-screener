# M-431：X 主候選、加權報酬指數、U 等權的月報酬與關係統計。
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup


def main():
    B, d, fs = setup(); U = fs.U
    CA = np.asarray(B.get('CAff'), np.float64); V = np.asarray(B.F['VALID'], bool)
    with np.errstate(all='ignore'): r = CA[1:] / CA[:-1] - 1
    r = np.vstack([np.full((1, CA.shape[1]), np.nan), r]); r[~(V & U)] = np.nan; r[np.abs(r) > 0.5] = np.nan
    S = pd.DataFrame({'X 主候選': pd.read_pickle(LAB / 'cache' / 'M426' / 'xdh5_full.pkl').reindex(d).fillna(0),
                      '加權報酬指數': B.P['index']['TAIEX_TR'].reindex(d).ffill().pct_change().fillna(0),
                      'U 等權': pd.Series(np.nanmean(r, axis=1), index=d).fillna(0)}).loc['2005-01-01':'2026-10-31']
    M = (1 + S).resample('ME').prod() - 1
    (LAB / 'cache' / 'M431').mkdir(parents=True, exist_ok=True); M.to_json(LAB / 'cache' / 'M431' / 'monthly.json', date_format='iso')
    L = ['# M-431：月報酬比較（X 主候選路徑平均、加權報酬指數、U 等權）\n', '| 期間 | 月數 | 月平均 X／加權／等權 | 相關 X–加權 | 相關 X–等權 | beta 對加權 | beta 對等權 | 上漲月捕獲（對等權） | 下跌月捕獲（對等權） | X 跑贏加權／等權的月份 |', '|' + '---|' * 10]
    for nm, a, b in (('2005–15', '2005', '2015'), ('2016–24', '2016', '2024'), ('2025–26/10', '2025', '2026'), ('全期', '2005', '2026')):
        m = M.loc[a:b]; x, t, e = m['X 主候選'], m['加權報酬指數'], m['U 等權']
        bt = np.cov(x, t)[0, 1] / t.var(); be = np.cov(x, e)[0, 1] / e.var()
        upc = x[e > 0].mean() / e[e > 0].mean(); dnc = x[e < 0].mean() / e[e < 0].mean()
        L.append(f'| {nm} | {len(m)} | {x.mean():+.1%}／{t.mean():+.1%}／{e.mean():+.1%} | {x.corr(t):.2f} | {x.corr(e):.2f} | {bt:.2f} | {be:.2f} | {upc:.0%} | {dnc:.0%} | {(x > t).mean():.0%}／{(x > e).mean():.0%} |')
    return dict(summary='\n'.join(L) + '\n', headline='月報酬比較', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
