# M-270：多頭換股月，X 候選只留「也在 T_ld 池」者（確認集：偶數代碼 2005–2015）。
# 執行：python lab/core/run.py M-270
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L165, M264, M268

LT, RT, NR = -0.15, 0.20, 1000


def main():
    B = Base(); S = L165.P1c(B)
    _, _, pool = M264.sig_arrays(B)
    X = M268.stock_rows(B, S, pool)
    Y = X[~X.odd & ~X.bear2]
    rng = np.random.default_rng(270)
    i, o = Y[Y.inT], Y[~Y.inT]
    a = (i.r <= LT).mean() - (o.r <= LT).mean(); b = (i.r >= RT).mean() - (o.r >= RT).mean(); c = i.r.mean() - o.r.mean()
    M = []
    for t, g in Y.groupby('t'):
        r = g.r.to_numpy(); n = len(r); m = g.inT.to_numpy(); k = int(m.sum())
        xr = r.sum() / max(n, 10); ir = r[m].sum() / max(k, 10)
        if 0 < k < n:
            rr = np.array([r[rng.choice(n, k, replace=False)].sum() / max(k, 10) for _ in range(NR)])
            pc = float((rr < ir).mean() + 0.5 * (rr == ir).mean()); rm = rr.mean()
        else: pc, rm = np.nan, ir
        M.append((t, n, k, xr, ir, rm, pc))
    M = pd.DataFrame(M, columns=['t', 'n', 'k', 'X', 'I', 'RND', 'pct'])
    e = (M.I - M.RND).mean(); pcm = M.pct.mean(); bad = M[M.X <= -0.05]
    ok = [c >= 0.01, a <= 0, e >= 0.003 and pcm >= 0.55, len(bad) > 0 and bad.I.mean() > bad.X.mean()]
    res = '確認集通過' if all(ok) else '確認集失敗（結案）'
    L = ['# M-270：多頭換股月，X 候選只留「也在 T_ld 池」者（確認集：偶數代碼 2005–2015）\n', f'**結論：{res}**\n']
    L.append(f'- {len(M)} 個月；持股月 {len(Y):,} 筆（在池 {len(i):,}、不在池 {len(o):,}）；每月在池中位數 {M.k.median():.0f}（X 候選 {M.n.median():.0f}）')
    L.append('\n| 指標 | 在池 | 不在池 | 在池 − 不在池 | 探索集（M-268） |'); L.append('|---|---|---|---|---|')
    L.append(f'| (a) 左尾率（≤ {LT:.0%}） | {(i.r <= LT).mean():.1%} | {(o.r <= LT).mean():.1%} | {a * 100:+.1f}pt | −1.5pt |')
    L.append(f'| 右尾率（≥ +{RT:.0%}） | {(i.r >= RT).mean():.1%} | {(o.r >= RT).mean():.1%} | {b * 100:+.1f}pt | +5.5pt |')
    L.append(f'| (c) 個股月平均 | {i.r.mean():+.2%} | {o.r.mean():+.2%} | {c * 100:+.2f}pt | +2.27pt |')
    L.append(f'| 個股月中位數 | {i.r.median():+.2%} | {o.r.median():+.2%} | {(i.r.median() - o.r.median()) * 100:+.2f}pt | +1.05pt |')
    L.append(f'| 含停損平均 | {i.rs.mean():+.2%} | {o.rs.mean():+.2%} | {(i.rs.mean() - o.rs.mean()) * 100:+.2f}pt | +1.98pt |')
    L.append('\n| 組合層 | X 原組合 | 只留交集 | 隨機剔除同檔數 |'); L.append('|---|---|---|---|')
    L.append(f'| 月平均 | {M.X.mean():+.2%} | {M.I.mean():+.2%} | {M.RND.mean():+.2%} |')
    L.append(f'| 最差月 | {M.X.min():+.1%} | {M.I.min():+.1%} | |')
    L.append(f'| (f) X 回檔月（{len(bad)} 個月）平均 | {bad.X.mean():+.2%} | {bad.I.mean():+.2%} | {bad.RND.mean():+.2%} |')
    L.append(f'\n- (e) 交集 − 隨機剔除 {e * 100:+.2f}pt／月；平均百分位 {pcm:.2f}（有效 {int(M.pct.notna().sum())} 個月）')
    L.append('- 通過條件 (c) ≥ +1pt／(a) ≤ 0／(e) ≥ +0.3pt 且 ≥ 0.55／(f) 交集 > X：' + '／'.join('✓' if x else '✗' for x in ok) + f' → **{res}**')
    return dict(summary='\n'.join(L) + '\n', headline=res, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
