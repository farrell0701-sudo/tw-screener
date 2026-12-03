# M-287：X 下跌開始後前幾天，分辨小回檔與大回撤。描述性。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L171, M264, M266
from M271 import auc
from M286 import roll_mean, roll_max
from L165 import END


def events(eq, trig, big=0.10):
    pk = eq.cummax(); dd = (eq / pk - 1).values; n = len(eq); out = []; i = 1
    while i < n:
        if dd[i] <= -trig and dd[i - 1] > -trig:
            j = i
            while j < n and dd[j] < 0: j += 1                      # 收復日
            p = i
            while p > 0 and dd[p - 1] < 0: p -= 1
            p -= 1                                                 # 前高日
            depth = dd[i:j].min(); out.append(dict(p=p, s=i, r=j, depth=depth, big=depth <= -big, low=i + int(np.argmin(dd[i:j]))))
            i = j
        else: i += 1
    return out, dd


def main():
    B = Base(); S = L171.XFix(B); d = pd.DatetimeIndex(B.dates)
    z = np.load(LAB / 'results/L174/series.npz', allow_pickle=True)
    xr = pd.Series(z['values'][:, list(z['names']).index('X')], index=pd.to_datetime(z['dates'], unit='D')).loc['2005-03-01':END]
    eq = (1 + xr).cumprod(); D = eq.index; ix = d.get_indexer(D)
    CA = np.asarray(B.F['CA'], np.float64); V = np.asarray(B.F['VALID'], bool); CA[~V] = np.nan
    ma20, ma50 = roll_mean(CA, 20), roll_mean(CA, 50); hi20, lo20 = roll_max(CA, 20, np.fmax), roll_max(CA, 20, np.fmin)
    r5 = np.full(CA.shape, np.nan); r5[5:] = CA[5:] / CA[:-5] - 1
    ok = np.isfinite(CA) & np.isfinite(ma50)
    hold = np.zeros(CA.shape, bool)
    for (t, c, i0, i1) in M266.cohorts(S): hold[i0:i1 + 1, c] = True
    tr = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), float), index=d).fillna(0); te = (1 + tr).cumprod()
    tdd = (te / te.rolling(60, min_periods=20).max() - 1).values; tr5 = te.pct_change(5).values
    s2 = np.r_[False, np.asarray(B.get('BEAR_BULLLINE'), bool)[:-1]]; s1 = np.r_[False, np.asarray(B.get('BELOW200'), bool)[:-1]]
    with np.errstate(all='ignore'):
        def fr(m, c): m = m & ok; n = m.sum(1); return np.where(n > 0, (c & m).sum(1) / n, np.nan)
        def md(m, X): return np.nanmedian(np.where(m & ok, X, np.nan), 1)
        def sd(m, X): return np.nanstd(np.where(m & ok, X, np.nan), 1)
        ALL = np.ones(CA.shape, bool)
        F = {'持股 站上MA20': fr(hold, CA > ma20), '持股 距20日高（中位）': md(hold, CA / hi20 - 1), '持股 5日跌>10%比例': fr(hold, r5 < -0.10),
             '持股 5日報酬標準差': sd(hold, r5), '全市場 站上MA50': fr(ALL, CA > ma50), '全市場 新高−新低': fr(ALL, CA >= hi20) - fr(ALL, CA <= lo20),
             '加權報酬指數 距60日高': tdd, '等權−加權 5日': np.nanmean(np.where(ok, r5, np.nan), 1) - tr5, '多空點空頭': s2.astype(float), '跌破200日線': s1.astype(float)}
    L = ['# M-287：X 開始下跌後，分辨小回檔與大回撤（≥10%）（2005-03～2024-12）\n']
    head = []
    for trig in (0.03, 0.05):
        E, dd = events(eq, trig)
        nb = sum(e['big'] for e in E)
        L.append(f'\n# 觸發 −{trig:.0%}：事件 {len(E)} 個，大回撤 {nb}（{nb/len(E):.0%}）\n')
        for k in (0, 5):
            rows = []
            for e in E:
                i = e['s'] + k
                if i >= len(D): continue
                if k > 0 and e['r'] > i and dd[e['s']:i + 1].min() <= -0.10: continue     # 已成大回撤，不納入
                g = ix[i]; r = dict(big=e['big'], y=D[e['p']].year, X跌幅=dd[i], 下跌天數=e['s'] - e['p'], depth=e['depth'],
                                    after=(e['depth'] - min(dd[i], 0)) if e['big'] else np.nan, reb=-min(dd[i], 0) if not e['big'] else np.nan)
                for nm, a in F.items(): r[nm] = a[g]
                rows.append(r)
            R = pd.DataFrame(rows); y = R['big'].values.astype(bool)
            excl = len(E) - len(R)
            L.append(f'\n## 決策點 k＝{k}（觸發後 {k} 日）：納入 {len(R)} 個（大 {y.sum()}），已跌破 −10% 而排除 {excl} 個\n')
            L.append('| 特徵 | 大回撤中位數 | 小回檔中位數 | AUC 全部 | 2005–15 | 2016–24 | 方向一致 |'); L.append('|---|---|---|---|---|---|---|')
            e1 = (R['y'] <= 2015).values
            for c in ['X跌幅', '下跌天數'] + list(F):
                x = R[c].values.astype(float); a = auc(y, x); a1 = auc(y[e1], x[e1]); a2 = auc(y[~e1], x[~e1])
                same = '是' if np.isfinite(a1) and np.isfinite(a2) and (a1 - .5) * (a2 - .5) > 0 else '否'
                L.append(f'| {c} | {np.nanmedian(x[y]):+.3f} | {np.nanmedian(x[~y]):+.3f} | {a:.2f} | {a1:.2f} | {a2:.2f} | {same} |')
                if trig == 0.03 and k == 5: head.append((abs(a - .5), c, a, a1, a2))
            L.append(f"\n- 實用性：大回撤在此決策點時 X 已跌 {np.nanmedian(R.loc[y,'X跌幅']):.1%}，最終深度中位數 {np.nanmedian(R.loc[y,'depth']):.1%}，之後再跌中位數 {np.nanmedian(R.loc[y,'after']):.1%}；"
                     f"小回檔在此時跌 {np.nanmedian(R.loc[~y,'X跌幅']):.1%}，之後回到前高（反彈 {np.nanmedian(R.loc[~y,'reb']):.1%}）。")
    hb = sorted(head, reverse=True)[:3]
    h = '；'.join(f'{c} AUC {a:.2f}（{a1:.2f}／{a2:.2f}）' for _, c, a, a1, a2 in hb)
    L.insert(1, f'**結論（觸發 −3%、k＝5，最強的 3 個特徵）：{h}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=h)


if __name__ == '__main__':
    print(main()['summary'])
