# M-437：X 持股比例從低檔回到滿倉作為空頭結束訊號。判準見 registry_M.md M-437。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
from M436 import xseries, START, END


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates)
    sim, X = xseries(B); ex = (1 + X).cumprod()
    tr = B.P['index']['TAIEX_TR'].reindex(d).ffill()
    rd = [i for i in sim.rd if START <= d[i] <= END]; n = pd.Series([len(sim.lists(i)) for i in rd], index=d[rd])
    fw = lambda s, t, k: s.iloc[min(s.index.get_loc(t) + k, len(s) - 1)] / s.loc[t] - 1 if s.index.get_loc(t) + k < len(s) else np.nan
    base = pd.DataFrame({k: [fw(tr, t, k) for t in n.index] for k in (60, 120, 250)}, index=n.index)
    L = [f'# M-437：X 名單數從 ≤k 回到 ≥10 的事件（{n.index[0]:%Y-%m}～{n.index[-1]:%Y-%m}，{len(n)} 次換股）\n',
         f'無條件（所有換股日）之後 60／120／250 日加權報酬指數平均：{base[60].mean():+.1%}／{base[120].mean():+.1%}／{base[250].mean():+.1%}；名單數 ≤3 的換股日占 {(n <= 3).mean():.0%}\n']
    for k in (3, 2, 5):
        ev = []; low = False
        for t, v in n.items():
            if v <= k: low = True
            elif low and v >= 10: ev.append(t); low = False
        L += [f'\n## k＝{k}{"（主）" if k == 3 else ""}：{len(ev)} 次', '| 事件日 | 指數距前 250 日低點 | 距低點（交易日） | 之後 60／120／250 日 指數 | 之後 60／120／250 日 X | 250 日內跌破事件日 −10% |', '|---|---|---|---|---|---|']
        for t in ev:
            w = tr.loc[:t].iloc[-250:]; lo_t = w.idxmin()
            f = tr.loc[t:].iloc[:251]; brk = (f / f.iloc[0] - 1).min() <= -0.10
            L.append(f'| {t:%Y-%m-%d} | {tr.loc[t] / w.min() - 1:+.1%} | {d.get_loc(t) - d.get_loc(lo_t)} | '
                     + '／'.join(f'{fw(tr, t, k_):+.1%}' if np.isfinite(fw(tr, t, k_)) else '—' for k_ in (60, 120, 250)) + ' | '
                     + '／'.join(f'{fw(ex, t, k_):+.1%}' if np.isfinite(fw(ex, t, k_)) else '—' for k_ in (60, 120, 250)) + f' | {"是" if brk else "否"} |')
    return dict(summary='\n'.join(L) + '\n', headline='持股回滿事件', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
