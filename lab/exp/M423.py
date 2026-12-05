# M-423：市場廣度（52 週新高比例 − 新低比例）與 20 日變化，對加權報酬指數未來報酬與 60 日內跌 ≥10% 的關係。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup

HS = [20, 60, 120]


def main():
    B, d, fs = setup(); T = len(d); U = fs.U
    CA = np.asarray(B.get('CAff'), np.float64); V = np.asarray(B.F['VALID'], bool)
    C = pd.DataFrame(np.where(V, CA, np.nan)).ffill()
    hi = C.rolling(250, min_periods=200).max().to_numpy(); lo = C.rolling(250, min_periods=200).min().to_numpy(); c = C.to_numpy()
    with np.errstate(all='ignore'):
        nh = np.where(U, (c >= 0.95 * hi).astype(float), np.nan); nl = np.where(U, (c <= 1.05 * lo).astype(float), np.nan)
    B1 = pd.Series(np.nanmean(nh, axis=1) - np.nanmean(nl, axis=1), index=d); B2 = B1 - B1.shift(20)
    TR = B.P['index']['TAIEX_TR'].reindex(d).ffill()
    idx = list(range(260, T - 121, 20))
    rows = []
    for i in idx:
        if d[i] > pd.Timestamp('2024-11-24'): break
        rec = dict(t=d[i], B1=B1.iloc[i - 1], B2=B2.iloc[i - 1])
        for h in HS: rec[f'r{h}'] = TR.iloc[i + h] / TR.iloc[i] - 1
        rec['dd60'] = (TR.iloc[i:i + 61] / TR.iloc[i]).min() - 1
        rows.append(rec)
    D = pd.DataFrame(rows).dropna(); D['per'] = np.where(D.t <= pd.Timestamp('2015-12-31'), '探索 2005–15', '確認 2016–2024-11')
    E = D[D.per == '探索 2005–15']
    L = ['# M-423：市場廣度因子（U 內 52 週新高比例 − 新低比例）與大盤未來表現（加權報酬指數；每 20 個交易日取樣）\n']
    verdict = {}
    for f, nm in (('B1', 'B1 廣度水準'), ('B2', 'B2 廣度 20 日變化')):
        q = E[f].quantile([0.1, 0.2, 0.4, 0.6, 0.8, 0.9]).to_numpy()
        def bucket(v): return int(np.searchsorted(q[[1, 2, 3, 4]], v, side='right'))
        D['q'] = D[f].apply(bucket)
        L.append(f'\n## {nm}（探索期五分位門檻：{", ".join(f"{x:+.2f}" for x in q[[1, 2, 3, 4]])}）')
        res = {}
        for per in ('探索 2005–15', '確認 2016–2024-11'):
            s = D[D.per == per]
            L.append(f'\n**{per}**（{len(s)} 筆）\n| 五分位 | 筆數 | 20 日 | 60 日 | 120 日 | 60 日內跌 ≥ 10% |\n|---|---|---|---|---|---|')
            for k in range(5):
                z = s[s.q == k]
                if len(z): L.append(f'| Q{k + 1}{"（最低）" if k == 0 else "（最高）" if k == 4 else ""} | {len(z)} | {z.r20.mean():+.1%} | {z.r60.mean():+.1%} | {z.r120.mean():+.1%} | {(z.dd60 <= -0.10).mean():.0%} |')
            for lab, m in (('極端最低 10%', s[f] <= q[0]), ('極端最高 10%', s[f] >= q[5])):
                z = s[m]
                if len(z): L.append(f'| {lab} | {len(z)} | {z.r20.mean():+.1%} | {z.r60.mean():+.1%} | {z.r120.mean():+.1%} | {(z.dd60 <= -0.10).mean():.0%} |')
            top, bot = s[s.q == 4], s[s.q == 0]
            res[per] = (top.r60.mean() - bot.r60.mean(), (top.dd60 <= -0.1).mean(), (bot.dd60 <= -0.1).mean())
        a, b = res['探索 2005–15'], res['確認 2016–2024-11']
        c1 = np.sign(a[0]) == np.sign(b[0]) and abs(a[0]) >= 0.03 and abs(b[0]) >= 0.03
        def ratio(x): return (x[1] + 1e-9) / (x[2] + 1e-9)
        c2 = (ratio(a) >= 1.5 and ratio(b) >= 1.5) or (ratio(a) <= 1 / 1.5 and ratio(b) <= 1 / 1.5)
        verdict[nm] = c1 or c2
        L.append(f'\n最高 − 最低 1/5 的 60 日報酬差：探索 {a[0]:+.1%}、確認 {b[0]:+.1%}；60 日內跌 ≥ 10% 比例 最高／最低：探索 {a[1]:.0%}／{a[2]:.0%}、確認 {b[1]:.0%}／{b[2]:.0%} → **{"有資訊" if verdict[nm] else "無一致資訊"}**')
    L.insert(1, '**' + '；'.join(f'{k}：{"有資訊" if v else "無一致資訊"}' for k, v in verdict.items()) + '**\n')
    return dict(summary='\n'.join(L) + '\n', headline='；'.join(f'{k} {"有" if v else "無"}' for k, v in verdict.items()), n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
