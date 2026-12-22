# M-489 補充檢查（結果後做，觀察）：T_ld 池低、營收池中 這一格；以及「檔數 → 之後報酬」的最大領先相關。
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M489
M489.main(); s = M489.main.S; D, ex, BI = s['D'], s['ex'], s['BI']; f = lambda x: f'{x * 100:+.2f}'
k = s['low']['T'] & ~s['low']['R'] & ~s['hi']['R']; g = np.split(np.nonzero(k)[0], np.nonzero(np.diff(np.nonzero(k)[0]) > 20)[0] + 1)
for n, y in (('T_ld 池', s['fut']['T']), ('營收池', s['fut']['R']), ('大盤', s['mk'])):
    z = y.copy()
    for v in (ex, ~ex): z[v] -= np.nanmean(y[v])
    b = np.nanpercentile([np.nanmean(z[i][k[i]]) for i in BI if k[i].any()], [2.5, 97.5]); a = np.array([np.nanmean(z[i]) for i in g]); q = np.asarray(D.year != 2008)
    print(n, '偏離', f(np.nanmean(z[k])), '95%', f(b[0]), f(b[1]), '｜排除 2008', f(np.nanmean(z[k & q])), '｜以段計', len(a), f(np.nanmean(a)), f't {np.nanmean(a) / (np.nanstd(a, ddof=1) / len(a) ** .5):+.1f}', f'為負 {(a < 0).mean():.0%}', '｜原始平均', f(np.nanmean(y[k & ex])), f(np.nanmean(y[k & ~ex])))
w = s['wk']; o = max(((abs(np.corrcoef(w[a][:-l], w[b][l:])[0, 1]), a, b, l) for a in ('ST', 'SR') for b in ('rT', 'rR') for l in range(1, 5))); print('檔數 → 之後報酬 最大 |r|', o)
