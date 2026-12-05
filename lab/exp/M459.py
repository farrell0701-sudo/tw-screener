# M-459：x_dh5 名單內依前一波漲幅（RUN）排序。判準見 registry_M.md M-459。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M403 import nw
from M458 import compact_roll, boot

START, END = pd.Timestamp('2005-02-01'), pd.Timestamp('2024-11-24')


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool) & V
    R4 = np.asarray(B.get('R4M'), np.float64); LU = np.asarray(B.get('LUL'), bool)
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    Cv = np.where(V & (Cf > 0), Cf, np.nan); CAf = pd.DataFrame(Cv).ffill().to_numpy(); Vc = V & np.isfinite(Cv)
    odd = pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 1).to_numpy()
    RUN = Cv / compact_roll(Cv, Vc, lambda s: s.rolling(250, min_periods=200).min().values) - 1
    xs = full.FullSim(engine.load_spec('x_dh5'), B)
    rd = [t for t in xs.rd if START <= d[t] <= END and t + 62 < T]
    rows, top = [], []
    for i, a in enumerate(rd):
        xl = np.array([j for j in xs.lists(a) if not LU[a + 1, j] and np.isfinite(OA[a + 1, j])], int)
        if len(xl) == 0: continue
        r = np.clip(OAf[a + 61] / OA[a + 1] - 1, -0.5, 0.95); bm = np.nanmean(r[U[a] & np.isfinite(OA[a + 1])]); e = r - bm
        v = pd.Series(RUN[a, xl])
        if len(xl) >= 6 and v.notna().sum() >= 6:
            q = v.rank(pct=True).to_numpy(); g = np.where(q <= 1 / 3, 1, np.where(q > 2 / 3, 3, 2)); g = np.where(np.isfinite(q), g, 0)
            ru = np.array([np.nanmax(CAf[a + 1:a + 61, j]) / OA[a + 1, j] - 1 for j in xl])
            rows.append(pd.DataFrame({'t': d[a], 'odd': odd[xl], 'g': g, 'e': e[xl], 'ru': ru}))
        if len(xl) > 10 and i + 1 < len(rd):
            b = rd[i + 1]; rr = np.clip(OAf[b + 1] / OA[a + 1] - 1, -0.5, 0.95); bm2 = np.nanmean(rr[U[a] & np.isfinite(OA[a + 1])]); ee = rr - bm2
            byrun = xl[np.argsort(-np.nan_to_num(RUN[a, xl], nan=-9))[:10]]; byr4 = xl[np.argsort(-np.nan_to_num(R4[a, xl], nan=-9))[:10]]
            top.append(dict(t=d[a], n=len(xl), run=np.nanmean(ee[byrun]), r4=np.nanmean(ee[byr4]), all=np.nanmean(ee[xl])))
    D = pd.concat(rows, ignore_index=True).dropna(subset=['e']); D = D[D.g > 0]
    sets = {'探索：奇數 2005–15': D[D.odd & (D.t <= '2015-12-31')], '確認：偶數 2005–2024-11': D[~D.odd], '全部 2016–2024-11': D[D.t >= '2016-01-01']}
    L = [f'# M-459：x_dh5 名單內依前一波漲幅排序（{D.t.nunique()} 個名單 ≥ 6 檔的換股日）\n',
         '| 資料集 | 組 | 筆數 | 平均 | 中位數 | 勝率 | 左尾 ≤ −20% | 右尾 ≥ +30% | 60 日最大漲幅中位數 |', '|---|---|---|---|---|---|---|---|---|']
    res = {}
    for sn, S in sets.items():
        for g in (1, 2, 3):
            s = S[S.g == g]
            L.append(f'| {sn} | T{g} | {len(s)} | {s.e.mean():+.2%} | {s.e.median():+.2%} | {(s.e > 0).mean():.0%} | {(s.e <= -0.2).mean():.1%} | {(s.e >= 0.3).mean():.1%} | {s.ru.median():+.1%} |')
        m = S.groupby(['t', 'g']).e.mean().unstack(); dif = (m[3] - m[1]).dropna(); mm, tt = nw(dif); lo, hi = boot(dif.values)
        s1, s3 = S[S.g == 1], S[S.g == 3]
        dl = (s3.e <= -0.2).mean() - (s1.e <= -0.2).mean(); dr = (s3.e >= 0.3).mean() - (s1.e >= 0.3).mean()
        res[sn] = dict(d=mm, t=tt, lo=lo, hi=hi, dl=dl, dr=dr, n=len(dif))
    L += ['', '| 資料集 | 月數 | T3 − T1（月平均） | NW t | 區塊抽樣 90% 區間 | 左尾增幅 | 右尾增幅 | 右尾 ≥ 2 × 左尾 |', '|---|---|---|---|---|---|---|---|']
    for sn, r in res.items():
        L.append(f'| {sn} | {r["n"]} | {r["d"]:+.2%} | {r["t"]:.1f} | {r["lo"]:+.2%}～{r["hi"]:+.2%} | {r["dl"] * 100:+.1f}pt | {r["dr"] * 100:+.1f}pt | {"✓" if r["dr"] >= 2 * r["dl"] else "✗"} |')
    Tp = pd.DataFrame(top)
    L += ['\n## 只報告：名單 > 10 檔的月份，取前 10 的下月開盤 → 開盤超額（月平均）', '| 期間 | 月數 | 名單平均檔數 | 依 RUN 前 10 | 依 R4 前 10 | 全部名單 | RUN 勝 R4 的月份比例 |', '|---|---|---|---|---|---|---|']
    for pn, s in (('2005–15', Tp[Tp.t <= '2015-12-31']), ('2016–2024-11', Tp[Tp.t >= '2016-01-01'])):
        if len(s): L.append(f'| {pn} | {len(s)} | {s.n.mean():.1f} | {s.run.mean():+.2%} | {s.r4.mean():+.2%} | {s["all"].mean():+.2%} | {(s.run > s.r4).mean():.0%} |')
    ks = list(sets)[:2]
    ok = all(res[s]['d'] >= 0.015 and res[s]['dr'] >= 2 * res[s]['dl'] for s in ks)
    tag = '名單內越強越好：成立' if ok else '名單內越強越好：不成立 → 小方向結案'
    L.append(f'\n**{tag}**')
    return dict(summary='\n'.join(L) + '\n', headline=tag, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
