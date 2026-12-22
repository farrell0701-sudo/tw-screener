# M-488 補充檢查（結果後做，屬觀察）：高檔時 10 日變化「下降」vs「上升」——區塊抽樣區間、獨立段數、排除 2008、換門檻。
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M487, M488
M488.main(); D, ex, st, F, BI = M488.main.D, M488.main.ex, M488.main.state, M487.main.full, M487.main.ctx['BI']; f = lambda x: f'{x * 100:+.2f}'
R, S = [], []
for pn, s in st.items():
    l, x = s['l'], s['x']
    for nm, y in F[pn]['TG'].items():
        for h in (.7, .8, .9):
            a, b = (l >= h) & (x <= 0), (l >= h) & (x > 0); z = [np.nanmean(y[i][a[i]]) - np.nanmean(y[i][b[i]]) for i in BI if a[i].any() and b[i].any()]; c = np.nanpercentile(z, [2.5, 97.5])
            g = lambda m: np.nanmean(y[a & m]) - np.nanmean(y[b & m]); k = np.nonzero(a)[0]; seg = 1 + (np.diff(k) > 20).sum()
            R.append(dict(股池=pn, 目標=nm, 高檔門檻=h, 天數=int(a.sum()), 段數=int(seg), 差_2005_15=f(g(ex)), 差_2016_24=f(g(~ex)), 排除2008=f(g(np.asarray(D.year != 2008))), 區間95=f'{f(c[0])}～{f(c[1])}'))
print(pd.DataFrame(R).to_string(index=False))
y = F['營收池']['TG']['X1 主候選']; s = st['營收池']; a, b = (s['l'] >= .8) & (s['x'] <= 0), (s['l'] >= .8) & (s['x'] > 0)
print('\nX1 逐年差（下降 − 上升）'); print({int(v): f(np.nanmean(y[a & (D.year == v)]) - np.nanmean(y[b & (D.year == v)])) for v in sorted(set(D.year)) if (a & (D.year == v)).sum() >= 5 and (b & (D.year == v)).sum() >= 5})
