# M-458：貼高股辨別因子（① 距 5 年高、② 淨值比自身位階、⑤ 緊實度、⑦ 前一波漲幅）。判準見 registry_M.md M-458。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M127 import _staged
from M403 import nw

START, END = pd.Timestamp('2005-02-01'), pd.Timestamp('2024-11-24')
FACT = [('D5', '① 距 5 年高', +1), ('PBP', '② 淨值比自身位階', -1), ('TGT', '⑤ 緊實度', -1), ('RUN', '⑦ 前一波漲幅', +1)]


def compact_roll(C, V, fn):
    """對每檔只用有效日做 rolling（無效日忽略），結果放回原位。"""
    out = np.full(C.shape, np.nan)
    for j in range(C.shape[1]):
        ix = np.nonzero(V[:, j] & np.isfinite(C[:, j]))[0]
        if len(ix) < 60: continue
        out[ix, j] = fn(pd.Series(C[ix, j]))
    return out


def boot(x, block=12, n=1000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; T = len(x); rng = np.random.default_rng(seed); k = int(np.ceil(T / block)); m = []
    for _ in range(n):
        st = rng.integers(0, T - block + 1, k); m.append(np.concatenate([x[s:s + block] for s in st])[:T].mean())
    return np.percentile(m, [5, 95])


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool) & V
    DH = np.asarray(B.get('DHC250'), np.float64); WR = np.asarray(B.get('WR50'), np.float64); R4 = np.asarray(B.get('R4M'), np.float64)
    LU = np.asarray(B.get('LUL'), bool)
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    Cv = np.where(V & (Cf > 0), Cf, np.nan); CAf = pd.DataFrame(Cv).ffill().to_numpy(); Vc = V & np.isfinite(Cv)
    odd = pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 1).to_numpy()
    # 因子
    F = {}
    F['D5'] = Cv / compact_roll(Cv, Vc, lambda s: s.rolling(1250, min_periods=500).max().values) - 1
    F['RUN'] = Cv / compact_roll(Cv, Vc, lambda s: s.rolling(250, min_periods=200).min().values) - 1
    def tgt(s):
        r = np.log(s).diff(); return (r.rolling(20, min_periods=18).std() / r.rolling(60, min_periods=55).std()).values
    F['TGT'] = compact_roll(Cv, Vc, tgt)
    raw = _staged('TaiwanStockPER', ['date', 'stock_id', 'PBR']); raw['date'] = pd.to_datetime(raw['date'])
    raw = raw[raw.PBR > 0]
    pb = raw.pivot_table(index='date', columns='stock_id', values='PBR').reindex(index=d).reindex(columns=pd.Index(np.asarray(B.keys).astype(str))).to_numpy(np.float64)
    del raw
    xs = full.FullSim(engine.load_spec('x_dh5'), B)
    rd = [t for t in xs.rd if START <= d[t] <= END and t + 62 < T]
    PBP = np.full((T, N), np.nan)
    for a in rd:
        w = pb[max(0, a - 751):a]; cur = pb[a - 1]; cnt = np.isfinite(w).sum(0)
        with np.errstate(all='ignore'): PBP[a] = np.where((cnt >= 250) & np.isfinite(cur), (w < cur).sum(0) / cnt, np.nan)
    F['PBP'] = PBP
    rows, corr = [], []
    for a in rd:
        pool = set(xs.pool(a).tolist())
        P = np.nonzero(U[a] & (DH[a] >= -0.05) & (WR[a] < 20) & ~LU[min(a + 1, T - 1)] & np.isfinite(OA[a + 1]))[0]
        if len(P) < 30: continue
        r = np.clip(OAf[a + 61] / OA[a + 1] - 1, -0.5, 0.95); bm = np.nanmean(r[U[a] & np.isfinite(OA[a + 1])]); e = r - bm
        ru = np.array([np.nanmax(CAf[a + 1:a + 61, j]) / OA[a + 1, j] - 1 for j in P])
        rec = pd.DataFrame({'t': d[a], 'odd': odd[P], 'G': [j in pool for j in P], 'e': e[P], 'ru': ru})
        cc = {'t': d[a]}
        for k, _, _ in FACT:
            v = pd.Series(F[k][a, P]); rec[k] = v.rank(pct=True).map(lambda q: np.nan if not np.isfinite(q) else (1 if q <= 1 / 3 else (3 if q > 2 / 3 else 2))).values
            cc[k + '_dh'] = v.corr(pd.Series(DH[a, P]), method='spearman'); cc[k + '_r4'] = v.corr(pd.Series(R4[a, P]), method='spearman')
        rows.append(rec); corr.append(cc)
    D = pd.concat(rows, ignore_index=True).dropna(subset=['e']); Cc = pd.DataFrame(corr)
    sets = {'探索：奇數 2005–15': D[D.odd & (D.t <= '2015-12-31')], '確認：偶數 2005–2024-11': D[~D.odd], '全部 2016–2024-11': D[D.t >= '2016-01-01']}
    L = [f'# M-458：貼高股辨別因子（{START:%Y-%m}～{END:%Y-%m-%d}，{D.t.nunique()} 個換股日，樣本 {len(D)} 筆）\n',
         '## 與距高、R4 的截面等級相關（每期平均）', '| 因子 | 距高 | R4 |', '|---|---|---|']
    for k, n, _ in FACT: L.append(f'| {n} | {Cc[k + "_dh"].mean():+.2f} | {Cc[k + "_r4"].mean():+.2f} |')
    verdict = {}
    for k, n, sg in FACT:
        L += [f'\n## {n}（三分組 T1 低 → T3 高；60 日超額相對 U 等權）',
              '| 資料集 | 組 | 筆數 | 平均 | 中位數 | 左尾 ≤ −20% | 右尾 ≥ +30% | 60 日最大漲幅中位數 |', '|---|---|---|---|---|---|---|---|']
        res = {}
        for sn, S in sets.items():
            S = S.dropna(subset=[k])
            for g in (1, 2, 3):
                s = S[S[k] == g]
                L.append(f'| {sn} | T{g} | {len(s)} | {s.e.mean():+.2%} | {s.e.median():+.2%} | {(s.e <= -0.2).mean():.1%} | {(s.e >= 0.3).mean():.1%} | {s.ru.median():+.1%} |')
            m = S.groupby(['t', k]).e.mean().unstack()
            dif = (m[3] - m[1]).dropna(); mm, tt = nw(dif); lo, hi = boot(dif.values)
            lt = lambda s: (s.e <= -0.2).mean()
            gm = S[S.G].groupby(['t', k]).e.mean().unstack(); nm = S[~S.G].groupby(['t', k]).e.mean().unstack()
            gd = (gm.get(3) - gm.get(1)).mean() if gm.shape[1] == 3 else np.nan; nd = (nm[3] - nm[1]).mean()
            res[sn] = dict(d=mm, t=tt, lo=lo, hi=hi, lt3=lt(S[S[k] == 3]), lt1=lt(S[S[k] == 1]), gd=gd, nd=nd)
        L += ['', '| 資料集 | T3 − T1（月平均） | NW t | 區塊抽樣 90% 區間 | G 內 T3 − T1 | N 內 T3 − T1 |', '|---|---|---|---|---|---|']
        for sn, r in res.items():
            L.append(f'| {sn} | {r["d"]:+.2%} | {r["t"]:.1f} | {r["lo"]:+.2%}～{r["hi"]:+.2%} | {r["gd"]:+.2%} | {r["nd"]:+.2%} |')
        ks = list(sets)[:2]
        if sg == +1 and k == 'RUN':
            sgn = np.sign(res[ks[0]]['d']) if np.sign(res[ks[0]]['d']) == np.sign(res[ks[1]]['d']) else 0
        else: sgn = sg
        if sgn == 0: ok = okg = False
        else:
            good = lambda r: sgn * r['d']; ltg = lambda r: r['lt3'] if sgn > 0 else r['lt1']; ltb = lambda r: r['lt1'] if sgn > 0 else r['lt3']
            ok = all(good(res[s]) >= 0.015 and ltg(res[s]) - ltb(res[s]) <= 0.01 for s in ks)
            okg = all(sgn * res[s]['gd'] > 0 for s in ks)
        verdict[n] = (ok, okg, sgn)
        L.append(f'\n判定（好組方向 {"T3" if sgn > 0 else ("T1" if sgn < 0 else "兩集不同向")}）：有分辨力 {"✓" if ok else "✗"}；營收以外仍有效 {"✓" if okg else "✗"}')
    L += ['\n## 總結'] + [f'- {n}：有分辨力 {"✓" if v[0] else "✗"}；G 內仍有效 {"✓" if v[1] else "✗"}' for n, v in verdict.items()]
    head = '；'.join(f'{n.split()[0]}{"✓" if v[0] else "✗"}' for n, v in verdict.items())
    return dict(summary='\n'.join(L) + '\n', headline=f'有分辨力：{head}', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
