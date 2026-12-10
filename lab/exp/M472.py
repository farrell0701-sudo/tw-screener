# M-472：關鍵 K 棒 × 前段結構 × 50 日線（2×2×2 描述）。判準見 registry_M.md M-472。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
from M403 import nw

START, END = pd.Timestamp('2005-02-01'), pd.Timestamp('2024-11-24')


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool) & V
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    H = np.asarray(B.F['HA'], np.float64); Lo = np.asarray(B.F['LA'], np.float64)
    C = pd.DataFrame(np.where(V & (Cf > 0), Cf, np.nan)).ffill()
    VOL = pd.DataFrame(np.where(V, np.load(LAB / 'cache' / 'panel' / 'V.npy', mmap_mode='r'), np.nan))
    ma = {n: C.rolling(n, min_periods=n).mean() for n in (5, 12, 20, 50)}
    sd = C.rolling(20, min_periods=20).std(); up = ma[20] + 2 * sd; bw = 4 * sd / ma[20]
    q20 = bw.rolling(250, min_periods=200).quantile(0.2)
    sq = (bw <= q20.shift(1)).astype(float)
    based = sq.shift(5).rolling(56, min_periods=40).max() > 0                       # t−60～t−5 曾整理
    align = (ma[5] > ma[12]) & (ma[12] > ma[20]) & (ma[20] > ma[20].shift(10))
    low60 = C.rolling(60, min_periods=50).min()
    S = (based & align.shift(1) & (C.shift(1) / low60.shift(1) - 1 <= 0.40)).to_numpy()
    ret = C.pct_change(fill_method=None)
    clv = np.where(H > Lo, (CA - Lo) / np.where(H > Lo, H - Lo, 1), 1.0)
    K = ((ret >= 0.05) & (VOL >= VOL.shift(1).rolling(20, min_periods=15).mean() * 3) & (C > up)).to_numpy() & (clv >= 0.8)
    above = (C.shift(1) > ma[50].shift(1)).to_numpy(); m50ok = ma[50].shift(1).notna().to_numpy()
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    LU = np.asarray(B.get('LUL'), bool)
    ex = {}
    for h in (5, 20, 60):
        a = np.minimum(np.arange(T) + 1, T - 1); b = np.minimum(np.arange(T) + 1 + h, T - 1)
        r = np.clip(OAf[b] / OA[a] - 1, -0.5, 0.5); bm = np.nanmean(np.where(U & np.isfinite(r), r, np.nan), axis=1); ex[h] = (r - bm[:, None]).astype(np.float32)
    Cn = C.to_numpy(); gap = np.full((T, N), np.nan); gap[:-1] = OA[1:] / Cn[:-1] - 1
    ok = U & m50ok & np.isfinite(S.astype(float))
    ok[:-1] &= ~LU[1:] & np.isfinite(OA[1:]); ok[-1] = False
    t0 = int(d.searchsorted(START)); tE = int(d.searchsorted(END, side='right')) - 1 - 61
    ok[:t0] = False; ok[tE + 1:] = False
    oddc = pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 1).to_numpy()
    yr = d.year.to_numpy()[:, None]; month = d.to_period('M').to_numpy()
    cell = np.where(S & K, 0, np.where(S & ~K, 1, np.where(~S & K, 2, 3)))
    names = ['A 結構＋觸發', 'B 結構、無觸發', 'C 無結構＋觸發', 'D 皆無']
    sets = {'探索：奇數 2005–15': ok & oddc[None, :] & (yr <= 2015), '確認：偶數 2005–2024-11': ok & ~oddc[None, :], '全部 2016–2024-11': ok & (yr >= 2016)}
    pos = {'全部': np.ones((T, N), bool), '50 日線上': above, '50 日線下': ~above}
    L = [f'# M-472：關鍵 K 棒 × 前段結構 × 50 日線（{START:%Y-%m}～{END:%Y-%m-%d}；開盤口徑、隔日漲停鎖死剔除）\n']
    R = {}
    for pn, pm in pos.items():
        L += [f'\n## {pn}', '| 資料集 | 格 | 筆數 | 隔日跳空 | 5 日 | 20 日 | 20 日中位數 | 60 日 | 左尾 20 日 ≤ −15% | 右尾 20 日 ≥ +20% |', '|---|---|---|---|---|---|---|---|---|---|']
        for sn, sm in sets.items():
            mon = {}
            for k in range(4):
                m = sm & pm & (cell == k); ii, jj = np.nonzero(m)
                e5, e20, e60, g = ex[5][ii, jj], ex[20][ii, jj], ex[60][ii, jj], gap[ii, jj]
                lt = np.nanmean(e20 <= -0.15); rt = np.nanmean(e20 >= 0.20)
                L.append(f'| {sn} | {names[k]} | {len(ii):,} | {np.nanmean(g):+.2%} | {np.nanmean(e5):+.2%} | {np.nanmean(e20):+.2%} | {np.nanmedian(e20):+.2%} | {np.nanmean(e60):+.2%} | {lt:.1%} | {rt:.1%} |')
                mon[k] = pd.Series(e20).groupby(month[ii]).mean(); R[(pn, sn, k, 'lt')] = lt
            for a_, b_ in ((0, 1), (0, 2), (2, 3), (1, 3)):
                x = (mon[a_] - mon[b_]).dropna(); mm, tt = nw(x) if len(x) > 12 else (np.nan, np.nan); R[(pn, sn, a_, b_)] = (mm, tt)
        L += ['', '| 資料集 | A − B（觸發增量） | A − C（結構增量） | C − D（單根觸發） | B − D（單獨結構） |', '|---|---|---|---|---|']
        for sn in sets:
            L.append(f'| {sn} | ' + ' | '.join(f'{R[(pn, sn, a_, b_)][0]:+.2%}（t {R[(pn, sn, a_, b_)][1]:.1f}）' for a_, b_ in ((0, 1), (0, 2), (2, 3), (1, 3))) + ' |')
    ks = list(sets)[:2]; verdict = {}
    for pn in pos:
        g = lambda a_, b_, s: R[(pn, s, a_, b_)][0]
        inc = all(g(0, 1, s) >= 0.01 and R[(pn, s, 0, 'lt')] - R[(pn, s, 1, 'lt')] <= 0.01 for s in ks)
        need = all(g(0, 2, s) >= 0.01 and g(2, 3, s) < 0.01 for s in ks)
        single = all(g(2, 3, s) >= 0.01 for s in ks)
        onlyS = all(g(0, 1, s) < 0.01 and g(1, 3, s) >= 0.01 for s in ks)
        verdict[pn] = '結構性現象' if inc and need else ('單根即有效' if single else ('只有結構有效、K 棒無增量' if onlyS else '無明確效果'))
        L.append(f'\n**{pn}：觸發有增量 {"✓" if inc else "✗"}；需要結構 {"✓" if need else "✗"} → {verdict[pn]}**')
    chg = verdict['50 日線上'] != verdict['50 日線下']
    L.append(f'\n**50 日線位置{"改變" if chg else "不改變"}結論**（線上：{verdict["50 日線上"]}；線下：{verdict["50 日線下"]}）')
    head = f'全部：{verdict["全部"]}；線上：{verdict["50 日線上"]}；線下：{verdict["50 日線下"]}'
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
