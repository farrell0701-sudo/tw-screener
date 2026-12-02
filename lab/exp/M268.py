# M-268：空頭換股月，X（L-165）候選只留「也在 T_ld 池」者（訊號分析；探索集奇數、確認集偶數；2005–2015）。
# 執行：python lab/core/run.py M-268
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L165, M264, M266

LT, RT, STOP, NR = -0.15, 0.20, -0.15, 1000


def stock_rows(B, S, pool):
    d = B.dates; OA, Cf, V = S.OA, S.Cf, S.V
    s1 = np.asarray(B.get('BELOW200'), bool); s2 = np.asarray(B.get('BEAR_BULLLINE'), bool)
    odd = np.array([str(k)[-1].isdigit() and int(str(k)[-1]) % 2 == 1 for k in B.keys])
    rows = []
    for (t, c, i0, i1) in M266.cohorts(S):
        if d[t].year > 2015 or len(c) == 0: continue
        last = i1 == S.TEND - 1
        for j in c:
            p0 = OA[i0, j]
            p1 = Cf[i1, j] if last else (OA[i1, j] if (V[i1, j] and OA[i1, j] > 0) else Cf[i1 - 1, j])
            r = p1 / p0 - 1; px = Cf[i0:i1, j] / p0 - 1; hit = np.nonzero(px <= STOP)[0]; rs = r
            if len(hit):
                k = i0 + hit[0] + 1
                if k < i1: rs = (OA[k, j] if (V[k, j] and OA[k, j] > 0) else Cf[k, j]) / p0 - 1
            rows.append((d[t], j, bool(pool[t, j]), r, rs, odd[j], bool(s2[t - 1]), bool(s1[t - 1])))
    return pd.DataFrame(rows, columns=['t', 'j', 'inT', 'r', 'rs', 'odd', 'bear2', 'bear1'])


def main():
    B = Base(); S = L165.P1c(B)
    _, _, pool = M264.sig_arrays(B)
    X = stock_rows(B, S, pool)
    L = ['# M-268：空頭換股月，X（L-165）候選只留「也在 T_ld 池」者（訊號分析；2005–2015）\n']
    L.append('狀態＝換股日前一日收盤；持有報酬＝t+1 開盤 → 下一換股日 +1 開盤；組合權重 1／max(n,10)、其餘現金；不含成本。\n')
    rng = np.random.default_rng(268)

    def analyze(Y, name, judge=True):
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
            M.append((t, n, k, xr, ir, rm, pc, r[~m].clip(max=0).sum() / max(n, 10), r.clip(max=0).sum() / max(n, 10)))
        M = pd.DataFrame(M, columns=['t', 'n', 'k', 'X', 'I', 'RND', 'pct', 'lossOut', 'lossAll'])
        e = (M.I - M.RND).mean(); pcm = M.pct.mean(); bad = M[M.X <= -0.05]
        L.append(f'## {name}\n')
        L.append(f'- {M.shape[0]} 個月；持股月 {len(Y):,} 筆（在池 {len(i):,}、不在池 {len(o):,}）；每月在池檔數中位數 {M.k.median():.0f}（X 候選 {M.n.median():.0f}）；在池 0 檔的月份 {int((M.k == 0).sum())}')
        L.append('\n| 指標 | 在池 | 不在池 | 在池 − 不在池 |'); L.append('|---|---|---|---|')
        L.append(f'| (a) 左尾率（≤ {LT:.0%}） | {(i.r <= LT).mean():.1%} | {(o.r <= LT).mean():.1%} | {a * 100:+.1f}pt |')
        L.append(f'| (b) 右尾率（≥ +{RT:.0%}） | {(i.r >= RT).mean():.1%} | {(o.r >= RT).mean():.1%} | {b * 100:+.1f}pt |')
        L.append(f'| (c) 個股月平均 | {i.r.mean():+.2%} | {o.r.mean():+.2%} | {c * 100:+.2f}pt |')
        L.append(f'| 個股月中位數 | {i.r.median():+.2%} | {o.r.median():+.2%} | {(i.r.median() - o.r.median()) * 100:+.2f}pt |')
        L.append(f'| 含停損平均 | {i.rs.mean():+.2%} | {o.rs.mean():+.2%} | {(i.rs.mean() - o.rs.mean()) * 100:+.2f}pt |')
        L.append('\n| 組合層（每月） | X 原組合 | 只留交集 | 隨機剔除同檔數 |'); L.append('|---|---|---|---|')
        L.append(f'| 月平均 | {M.X.mean():+.2%} | {M.I.mean():+.2%} | {M.RND.mean():+.2%} |')
        L.append(f'| 最差月 | {M.X.min():+.1%} | {M.I.min():+.1%} | |')
        L.append(f'| X 回檔月（≤ −5%，{len(bad)} 個月）平均 | {bad.X.mean():+.2%} | {bad.I.mean():+.2%} | {bad.RND.mean():+.2%} |')
        L.append(f'\n- (e) 交集 − 隨機剔除：{e * 100:+.2f}pt／月；實際值在隨機分布的平均百分位 {pcm:.2f}（有效 {int(M.pct.notna().sum())} 個月）')
        if len(bad): L.append(f'- X 回檔月虧損中「不在池」者占比：{bad.lossOut.sum() / bad.lossAll.sum():.0%}（不在池持股占比 {1 - (bad.k / bad.n).mean():.0%}）')
        return dict(a=a, b=b, c=c, e=e, p=pcm)

    ex = analyze(X[X.odd & X.bear2], '探索集（奇數代碼，S2 空頭換股月）')
    nom = [ex['a'] <= -0.03, ex['b'] >= -0.03, ex['c'] >= 0.01, ex['e'] >= 0.005 and ex['p'] >= 0.8]
    L.append(f"\n- 提名條件 (a) ≤ −3pt／(b) ≥ −3pt／(c) ≥ +1pt／(e) ≥ +0.5pt 且百分位 ≥ 0.8：" + '／'.join('✓' if x else '✗' for x in nom))
    if all(nom):
        L.append('- **提名**，依登記進行確認集。\n')
        cf = analyze(X[~X.odd & X.bear2], '確認集（偶數代碼，S2 空頭換股月）')
        ok = [cf['a'] <= -0.015, cf['c'] >= 0.005, cf['e'] >= 0 and cf['p'] >= 0.7]
        res = '確認集通過' if all(ok) else '確認集失敗（結案）'
        L.append(f"\n- 確認條件 (a) ≤ −1.5pt／(c) ≥ +0.5pt／(e) ≥ 0 且百分位 ≥ 0.7：" + '／'.join('✓' if x else '✗' for x in ok) + f' → **{res}**')
        head = f'探索集提名；{res}'
    else:
        head = '探索集未提名（結案；確認集未開啟）'; L.append(f'- **{head}**')
    L.append('\n---\n以下只報告、不判讀：\n')
    analyze(X[X.odd & X.bear1], '參考：探索集，S1（MA200）空頭換股月')
    analyze(X[X.odd & ~X.bear2], '參考：探索集，S2 多頭換股月')
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
