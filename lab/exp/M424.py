# M-424：恐慌段（B1 < −0.10）發生時加權指數已跌多少；廣度線與指數的週資料圖。
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup

END = pd.Timestamp('2024-11-24')


def main():
    B, d, fs = setup(); U = fs.U
    CA = np.asarray(B.get('CAff'), np.float64); V = np.asarray(B.F['VALID'], bool)
    C = pd.DataFrame(np.where(V, CA, np.nan)).ffill()
    hi = C.rolling(250, min_periods=200).max().to_numpy(); lo = C.rolling(250, min_periods=200).min().to_numpy(); c = C.to_numpy()
    with np.errstate(all='ignore'):
        nh = np.where(U, (c >= 0.95 * hi).astype(float), np.nan); nl = np.where(U, (c <= 1.05 * lo).astype(float), np.nan)
    B1 = pd.Series(np.nanmean(nh, axis=1) - np.nanmean(nl, axis=1), index=d)
    P = B.P['index']['TAIEX_P'].reindex(d).ffill(); DD = P / P.rolling(250, min_periods=200).max() - 1
    m = (d >= pd.Timestamp('2005-02-01')) & (d <= END)
    b, p, dd = B1[m], P[m], DD[m]; idx = np.nonzero((b < -0.10).to_numpy())[0]
    segs = []
    for k in idx:
        if segs and k - segs[-1][1] < 20: segs[-1][1] = k
        else: segs.append([k, k])
    segs = [s for s in segs if s[1] - s[0] + 1 >= 5]
    L = ['# M-424：恐慌段（廣度 B1 < −0.10）發生時加權指數已跌多少（2005-02～2024-11-24）\n',
         '| 段 | 首次跌破日 | 當時指數距高 | B1 最低日 | B1 最低值 | 當時指數距高 | 指數最低日（±60 日） | 指數最低距高 | B1 最低比指數最低 | 首次跌破後指數再跌 |', '|' + '---|' * 10]
    first_dd, bmin_dd, further, lags = [], [], [], []
    for n, (a, z) in enumerate(segs, 1):
        bm = a + int(np.argmin(b.iloc[a:z + 1].to_numpy()))
        w0, w1 = max(0, a - 60), min(len(p) - 1, z + 60); pm = w0 + int(np.argmin(p.iloc[w0:w1 + 1].to_numpy()))
        fd = dd.iloc[a]; bd = dd.iloc[bm]; pdd = dd.iloc[pm]; fur = p.iloc[a:w1 + 1].min() / p.iloc[a] - 1; lag = bm - pm
        first_dd.append(fd); bmin_dd.append(bd); further.append(fur); lags.append(lag)
        L.append(f'| {n} | {b.index[a]:%Y-%m-%d} | {fd:.0%} | {b.index[bm]:%Y-%m-%d} | {b.iloc[bm]:+.2f} | {bd:.0%} | {p.index[pm]:%Y-%m-%d} | {pdd:.0%} | {"早" if lag < 0 else "晚" if lag > 0 else "同日"} {abs(lag)} 個交易日 | {fur:.0%} |')
    allp = dd[b < -0.10]
    L.append(f'\n共 {len(segs)} 段。首次跌破時指數距高 中位數 {np.median(first_dd):.0%}（範圍 {min(first_dd):.0%}～{max(first_dd):.0%}）；B1 最低日指數距高 中位數 {np.median(bmin_dd):.0%}；首次跌破後指數再跌 中位數 {np.median(further):.0%}（最深 {min(further):.0%}）；B1 最低日相對指數最低日 中位數 {np.median(lags):+.0f} 個交易日（負＝較早）。')
    L.append(f'\n全部恐慌日（{len(allp)} 日）的指數距高：中位數 {allp.median():.0%}、25% 分位 {allp.quantile(0.25):.0%}、75% 分位 {allp.quantile(0.75):.0%}。')
    wk = pd.DataFrame({'taiex': p, 'b1': b}).resample('W-FRI').last().dropna()
    (LAB / 'cache' / 'M424').mkdir(parents=True, exist_ok=True)
    json.dump({'d': [x.strftime('%Y-%m-%d') for x in wk.index], 'taiex': [round(v, 1) for v in wk.taiex], 'b1': [round(v, 3) for v in wk.b1],
               'segs': [[b.index[a].strftime('%Y-%m-%d'), b.index[z].strftime('%Y-%m-%d')] for a, z in segs]}, open(LAB / 'cache' / 'M424' / 'weekly.json', 'w'))
    return dict(summary='\n'.join(L) + '\n', headline=f'恐慌段 {len(segs)} 段，首次跌破時指數距高中位數 {np.median(first_dd):.0%}', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
