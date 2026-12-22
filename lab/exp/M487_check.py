# M-487 補充檢查（結果後做，屬觀察）：極低檔數的日子集中在幾段事件；拿掉 2008 後還剩什麼。
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M487
M487.main(); f = lambda x: f'{x * 100:+.2f}'
for (pn, (D, c, mk, dd, pool)), N in zip(M487.main.keep.items(), (10, 2, 2)):
    k = np.nonzero(c <= N)[0]; sp = np.split(k, np.nonzero(np.diff(k) > 60)[0] + 1); D = pd.DatetimeIndex(D); base = {True: mk[D < '2016'].mean(), False: mk[D >= '2016'].mean()}
    print(f'\n== {pn} 檔數 ≤ {N}：{len(k)} 天、{len(sp)} 段（相隔 > 60 交易日算新的一段）')
    print(pd.DataFrame([dict(起=str(D[g[0]].date()), 迄=str(D[g[-1]].date()), 天數=len(g), 大盤20日=f(mk[g].mean()), 股池20日=f(np.nanmean(pool[g])), 首日後60日最大跌幅=f(dd[g[0]])) for g in sp]).to_string(index=False))
    a = np.array([mk[g].mean() - base[bool(D[g[0]] < pd.Timestamp('2016'))] for g in sp]); print(f'以段為單位：大盤超出無條件平均 {f(a.mean())}，t {a.mean() / (a.std(ddof=1) / len(a) ** .5):+.1f}，為負 {(a < 0).sum()}／{len(a)}')
    e = (D < '2016') & (c <= N); print('2005–15：', f(mk[e].mean()), '｜排除 2008：', f(mk[e & (D.year != 2008)].mean()), f'（{(e & (D.year != 2008)).sum()} 天）', '｜只看 2008：', f(mk[e & (D.year == 2008)].mean()), f'（{(e & (D.year == 2008)).sum()} 天）')
