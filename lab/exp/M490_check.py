# M-490 補充檢查（結果後做，觀察）：集中年份；高檔上升「段的第一天」是否特別強。
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M490
M490.main(); X = M490.main.X; D, ex, yy, seg, df, idx, mi = (X[k] for k in ('D', 'ex', 'yy', 'seg', 'df', 'idx', 'mi')); f = lambda x: f'{x * 100:+.2f}'; mk = mi[idx + 21] / mi[idx + 1] - 1
for nm, hs, ht in (('奇→偶', 1, 0), ('偶→奇', 0, 1)):
    a, b = X['sig'](hs); y = X['tgt'][ht]['X1']; m = ~np.isin(yy, (2006, 2007, 2021, 2022)); print(nm, '排除 2006、2007、2021、2022：HD−HU', f(df(y, a, b, m & ex)), f(df(y, a, b, m & ~ex)), '平移 p（只留其他年）', f"{X['shift'](np.where(m, y, np.nan), a, b)[0]:.1%}")
    k = seg(b); n = len(idx); z = y.copy()
    for v in (ex, ~ex): z[v] -= np.nanmean(y[v])
    sh = np.array([np.nanmean(z[(k + s) % n]) for s in range(60, n - 60)]); rest = b.copy(); rest[k] = False
    print('  HU 段首日', len(k), 'X1', f(np.nanmean(y[k[ex[k]]])), f(np.nanmean(y[k[~ex[k]]])), '大盤', f(mk[k[ex[k]]].mean()), f(mk[k[~ex[k]]].mean()), '同期全部 X1', f(np.nanmean(y[ex])), f(np.nanmean(y[~ex])), '大盤', f(mk[ex].mean()), f(mk[~ex].mean()), '超出平均', f(np.nanmean(z[k])), f'平移 p {(sh >= np.nanmean(z[k])).mean():.1%}', '其餘 HU 日 X1', f(np.nanmean(y[rest & ex])), f(np.nanmean(y[rest & ~ex])), '逐年數', dict(zip(*np.unique(yy[k], return_counts=True))))
