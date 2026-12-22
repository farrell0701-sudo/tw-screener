# M-488 補充檢查 2（結果後做，觀察）：「低檔」只用 250 日排名時，2008 下半年的極低檔數被歸為中間；改用絕對占比門檻或聯集，重算「低檔回升 − 續降」與即時事件。
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M487
M487.main(); X, F = M487.main.ctx, M487.main.full; d, idx, ex, BI = X['d'], X['idx'], X['ex'], X['BI']; D = d[idx]; f = lambda x: f'{x * 100:+.2f}'; R, E = [], []
for pn, F_ in F.items():
    cnt, sz, TG = F_['cnt'], F_['sz'], F_['TG']; S = np.where(sz >= 10, cnt / np.maximum(sz, 1), 0.0); L = pd.Series(S).rolling(250, min_periods=200).rank(pct=True).to_numpy(); dl = np.r_[np.full(10, np.nan), S[10:] - S[:-10]]; cut = np.quantile(S[idx][ex], .2)
    for n, lowT in (('原：250 日排名', L <= .2), ('絕對：占比 ≤ 2005–15 最低 1/5', S <= cut), ('聯集', (L <= .2) | (S <= cut))):
        lo = lowT[idx]; up, dn = lo & (dl[idx] > 0), lo & (dl[idx] <= 0)
        for t in [k for k in TG if k != '近高股']:
            y = TG[t]; z = [np.nanmean(y[i][up[i]]) - np.nanmean(y[i][dn[i]]) for i in BI if up[i].any() and dn[i].any()]; c = np.nanpercentile(z, [.85, 99.15]); g = lambda m: np.nanmean(y[up & m]) - np.nanmean(y[dn & m])
            R.append(dict(股池=pn, 低檔定義=n, 目標=t, 回升天數=int(up.sum()), 續降天數=int(dn.sum()), y2005_15=f(g(ex)), y2016_24=f(g(~ex)), 排除2008=f(g(np.asarray(D.year != 2008))), 區間98=f'{f(c[0])}～{f(c[1])}'))
        ev = []
        for i, t in enumerate(idx):
            if lowT[t] and dl[t] > 0 and dl[t - 1] <= 0 and (not ev or i - ev[-1] > 20): ev.append(i)
        ev = np.array(ev); y = TG['大盤']
        for k, v in (('2005–15', ex), ('2016–24', ~ex)): a = ev[v[ev]]; E.append(dict(股池=pn, 低檔定義=n, 期間=k, 轉升次數=len(a), 大盤20日=f(y[a].mean()), 股池20日=f(np.nanmean(TG['整體股池'][a])), 同期全部日子大盤=f(y[v].mean())))
print(pd.DataFrame(R).to_string(index=False)); print(); print(pd.DataFrame(E).to_string(index=False))
