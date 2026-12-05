# M-466：期貨部位資料（大額交易人、三大法人）與之後台指期報酬（登記見 registry_M.md M-466）
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'exp'))
import M463 as B

CUT = B.CUT
BINS = [(-np.inf, -1, 'z ≤ −1'), (-1, 0, '−1～0'), (0, 1, '0～1'), (1, np.inf, 'z > 1')]


def zscore(x):
    m = x.shift(1).rolling(250, min_periods=120).mean(); s = x.shift(1).rolling(250, min_periods=120).std()
    return (x - m) / s


def signals(D, days):
    fs = sorted(glob.glob(str(D / 'staged/TaiwanFuturesOpenInterestLargeTraders/*.parquet')))
    lt = pd.concat([pd.read_parquet(f).query("futures_id == 'TX' and contract_type == 'all'") for f in fs])
    lt['date'] = pd.to_datetime(lt['date']); lt = lt[lt.date <= CUT].drop_duplicates('date').set_index('date').sort_index()
    moi = lt['market_open_interest'].astype(float)
    r1 = ((lt['sell_top10_specific_open_interest'] - lt['buy_top10_specific_open_interest']) / moi)
    ii = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(D / 'staged/TaiwanFuturesInstitutionalInvestors/*.parquet')))])
    ii = ii[ii.futures_id.isin(['TX', 'MTX'])].copy(); ii['date'] = pd.to_datetime(ii.date); ii = ii[ii.date <= CUT]
    ii['net'] = (ii.long_open_interest_balance_volume - ii.short_open_interest_balance_volume) * np.where(ii.futures_id == 'MTX', 0.25, 1.0)
    allnet = ii.groupby('date').net.sum(); fnet = ii[ii.institutional_investors == '外資'].groupby('date').net.sum()
    r3 = (-allnet / moi.reindex(allnet.index)).dropna(); r5 = (-fnet / moi.reindex(fnet.index)).dropna()
    S = {'V1 大額淨空比水準': zscore(r1), 'V2 大額淨空比 5 日變化': zscore(r1.diff(5)),
         'V3 三大法人合計淨空水準': zscore(r3), 'V4 三大法人合計 5 日變化': zscore(r3.diff(5)), 'V5 外資單獨淨空水準': zscore(r5)}
    return {k: v.reindex(days) for k, v in S.items()}


def fwd(cf, h):
    """t 日訊號 → t+1 開盤進、t+1+h 開盤出（同一合約價格逐日連乘，不扣成本）。"""
    oc = (cf.c / cf.o).fillna(1.0); co = (cf.o / cf.cprev).fillna(1.0)
    lo, lc = np.log(oc.to_numpy()), np.log(co.to_numpy()); n = len(oc); out = np.full(n, np.nan)
    for t in range(n - h - 1):
        out[t] = lo[t + 1:t + 1 + h].sum() + lc[t + 2:t + 2 + h].sum()
    return pd.Series(np.expm1(out), index=cf.index)


def table(z, F5, F20, a, b, rng):
    d = pd.DataFrame({'z': z, 'f5': F5, 'f20': F20}).loc[a:b].dropna()
    rows = []
    for lo, hi, lab in BINS:
        g = d[(d.z > lo) & (d.z <= hi)]
        rows.append((lab, len(g), g.f5.mean(), g.f20.mean(), g.f20.median(), (g.f20 > 0).mean()))
    diff = d[d.z > 1].f20.mean() - d[d.z <= -1].f20.mean()
    return rows, diff, d


def boot(d, rng, n=1000, blk=60):
    idx = np.arange(len(d)); nb = int(np.ceil(len(d) / blk)); hi = d.z.to_numpy() > 1; lo = d.z.to_numpy() <= -1; f = d.f20.to_numpy(); out = []
    for _ in range(n):
        st = rng.integers(0, max(1, len(d) - blk), nb); s = np.concatenate([idx[x:x + blk] for x in st])[:len(d)]
        if hi[s].sum() and lo[s].sum(): out.append(f[s][hi[s]].mean() - f[s][lo[s]].mean())
    return np.percentile(out, [5, 95])


def main():
    f, exp, ix, tr = B.load(); cf = B.continuous(f, exp); D = B.twd()
    S = signals(D, cf.index); F5, F20 = fwd(cf, 5), fwd(cf, 20)
    segA = {'探索 2007–15': ('2007-01-01', '2015-12-31'), '確認 2016–24/11': ('2016-01-01', '2024-11-24')}
    segB = {'前段 2018-06～2020': ('2018-06-01', '2020-12-31'), '後段 2021～24/11': ('2021-01-01', '2024-11-24')}
    rng = np.random.default_rng(466)
    L = ['# M-466：期貨部位資料與之後台指期報酬（t+1 開盤進、開對開、不扣成本；z 越大越偏空）\n']
    allF20 = {s: F20.loc[a:b].mean() for s, (a, b) in {**segA, **segB}.items()}
    L.append('全部日子之後 20 日平均：' + '、'.join(f'{k} {v:+.2%}' for k, v in allF20.items()) + '\n')
    verdict = {}; heads = []
    for k, z in S.items():
        segs = segA if k.startswith(('V1', 'V2')) else segB
        L.append(f'## {k}\n')
        L.append('| 區段 | 組 | 天數 | 之後 5 日平均 | 之後 20 日平均 | 20 日中位數 | 20 日上漲比例 |\n|---|---|---|---|---|---|---|')
        diffs = []; pooled = []
        for s, (a, b) in segs.items():
            rows, diff, d = table(z, F5, F20, a, b, rng); diffs.append(diff); pooled.append(d)
            for lab, n, m5, m20, md, up in rows:
                L.append(f'| {s} | {lab} | {n} | {m5:+.2%} | {m20:+.2%} | {md:+.2%} | {up:.0%} |')
        ci = boot(pd.concat(pooled), rng)
        ok = all(x <= -0.015 for x in diffs) and ci[1] < 0
        verdict[k] = ok
        L.append(f'\n「z > 1」−「z ≤ −1」20 日差：' + '、'.join(f'{s} {x:+.2%}' for s, x in zip(segs, diffs))
                 + f'；兩段合併區塊抽樣 90% 區間［{ci[0]:+.2%}，{ci[1]:+.2%}］→ **{"通過" if ok else "不通過"}**\n')
        heads.append(f'{k[:2]} {"/".join(f"{x:+.1%}" for x in diffs)}')
    npass = sum(verdict.values())
    L.append(f'\n**判定：{npass}／5 個變體通過** ' + ('（' + '、'.join(k for k, v in verdict.items() if v) + '）' if npass else ''))
    return dict(summary='\n'.join(L), headline=f'{npass}/5 通過；20 日差 ' + '；'.join(heads), n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
