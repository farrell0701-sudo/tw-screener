# M-421：X 選股與主候選的月線狀態（下彎／平緩／上彎、月線下）分布與 60 日超額。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup, xsel


def main():
    B, d, fs = setup(); T = len(d); U, OA = fs.U, fs.OA
    CA = np.asarray(B.get('CAff'), np.float64); C = pd.DataFrame(CA); MA = C.rolling(20).mean().to_numpy(); H250 = C.rolling(250).max().to_numpy()
    rec = []
    for i in sorted(fs.rd):
        if not (pd.Timestamp('2005-02-01') <= d[i] <= pd.Timestamp('2026-11-13')) or i + 61 >= T or i < 260: continue
        t = i - 1; c = CA[t]
        with np.errstate(all='ignore'): sl = MA[t] / MA[t - 5] - 1; below = c < MA[t]; dh = c / H250[t] - 1
        o = OA[i + 61].copy(); bad = ~(o > 0); o[bad] = CA[i + 61][bad]
        with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
        ok = U[i] & (OA[i + 1] > 0) & np.isfinite(r); x = r - r[ok].mean(); p10, p90 = np.percentile(x[ok], [10, 90])
        xs = xsel(B, fs, i) & (OA[i + 1] > 0) & np.isfinite(x) & np.isfinite(sl)
        per = '2005-02～2024-12' if d[i] <= pd.Timestamp('2024-12-31') else '2025-01～2026-08'
        for g, m in (('X 選股', xs), ('主候選', xs & (dh >= -0.05))):
            for j in np.nonzero(m)[0]:
                st = '下彎' if sl[j] < 0 else ('平緩' if sl[j] < 0.005 else '上彎')
                rec.append(dict(per=per, g=g, st=st, below=bool(below[j]), x=x[j], lo=x[j] < p10, hi=x[j] > p90))
    D = pd.DataFrame(rec)
    L = ['# M-421：X 選股的月線狀態（全部代碼；60 日超額＝減同日 U 平均）\n']
    for per in ('2005-02～2024-12', '2025-01～2026-08'):
        for g in ('X 選股', '主候選'):
            s = D[(D.per == per) & (D.g == g)]
            L.append(f'\n## {g}｜{per}（{len(s):,} 筆）\n| 月線狀態 | 筆數 | 占比 | 60 日超額 | 左尾 | 右尾 |\n|---|---|---|---|---|---|')
            for st in ('下彎', '平緩', '上彎'):
                z = s[s.st == st]
                if len(z): L.append(f'| {st} | {len(z):,} | {len(z) / len(s):.1%} | {z.x.mean():+.2%} | {z.lo.mean():.1%} | {z.hi.mean():.1%} |')
            z = s[s.below]
            L.append(f'| （收盤在月線下） | {len(z):,} | {len(z) / len(s):.1%} | {z.x.mean() if len(z) else np.nan:+.2%} | {z.lo.mean() if len(z) else np.nan:.1%} | {z.hi.mean() if len(z) else np.nan:.1%} |')
    return dict(summary='\n'.join(L) + '\n', headline='X 選股月線狀態分布', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
