# M-267：L-165 候選名單內低 beta 是否「少跌但不少漲」（訊號分析，L-118 第一步；探索集奇數代碼、確認集偶數代碼，2005–2015）。
# 執行：python lab/core/run.py M-267
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L165, M266

LT, RT, STOP, BAD, GOOD = -0.15, 0.20, -0.15, -0.05, 0.05


def main():
    B = Base(); S = L165.P1c(B); d = B.dates
    R = M266.daily_returns(B); trr = np.nan_to_num(np.asarray(B.get('TAIEX_TR_RET'), np.float64))
    s2 = np.asarray(B.get('BEAR_BULLLINE'), bool)
    OA, Cf, V = S.OA, S.Cf, S.V
    odd = np.array([int(str(k)[-1]) % 2 == 1 if str(k)[-1].isdigit() else False for k in B.keys])
    rows = []
    for (t, c, i0, i1) in M266.cohorts(S):
        if d[t].year > 2015 or len(c) == 0: continue
        bt = M266.beta_at(R, trr, t)
        last = i1 == S.TEND - 1
        for j in c:
            p0 = OA[i0, j]
            if last: p1 = Cf[i1, j]
            else: p1 = OA[i1, j] if (V[i1, j] and OA[i1, j] > 0) else Cf[i1 - 1, j]
            r = p1 / p0 - 1
            # 含停損：收盤較進場跌 ≥ 15%，次日開盤出場
            px = Cf[i0:i1, j] / p0 - 1; hit = np.nonzero(px <= STOP)[0]; rs = r
            if len(hit):
                k = i0 + hit[0] + 1
                if k < i1: rs = (OA[k, j] if (V[k, j] and OA[k, j] > 0) else Cf[k, j]) / p0 - 1
            rows.append((d[t], j, bt[j], r, rs, odd[j], s2[t]))
    X = pd.DataFrame(rows, columns=['t', 'j', 'beta', 'r', 'rs', 'odd', 'bear'])
    L = ['# M-267：L-165 候選名單內低 beta 是否「少跌但不少漲」（訊號分析；2005–2015）\n']
    L.append('每月候選內以 β 中位數分低／高兩半；持有報酬＝t+1 開盤 → 下一換股日 +1 開盤；不含成本（兩組相同）。\n')

    def block_p(x, nb=2000, blk=12, seed=267):
        x = np.asarray(x); n = len(x)
        if n < 2: return np.nan
        rng = np.random.default_rng(seed); k = int(np.ceil(n / blk)); out = []
        for _ in range(nb):
            st = rng.integers(0, max(n - blk + 1, 1), k); idx = np.concatenate([np.arange(s, min(s + blk, n)) for s in st])[:n]
            out.append(x[idx].mean())
        return float((np.array(out) > 0).mean())

    def analyze(Y, name):
        Y = Y.dropna(subset=['beta']).copy()
        cnt = Y.groupby('t').beta.transform('count'); Y = Y[cnt >= 4]
        Y['low'] = Y.beta <= Y.groupby('t').beta.transform('median')
        lo, hi = Y[Y.low], Y[~Y.low]
        a = (lo.r <= LT).mean() - (hi.r <= LT).mean(); b_ = (lo.r >= RT).mean() - (hi.r >= RT).mean(); c_ = lo.r.mean() - hi.r.mean()
        M = Y.groupby('t').apply(lambda g: pd.Series(dict(all=g.r.mean(), lo=g[g.low].r.mean(), hi=g[~g.low].r.mean(),
                                                          los=g[g.low].rs.mean(), his=g[~g.low].rs.mean(), bear=g.bear.iloc[0])))
        M['dif'] = M.lo - M.hi; bad = M[M['all'] <= BAD]; good = M[M['all'] >= GOOD]
        dd = bad.dif.mean() if len(bad) else np.nan; p = block_p(bad.dif.values) if len(bad) > 1 else np.nan
        loss = bad[['lo', 'hi']].clip(upper=0).sum()
        L.append(f'## {name}\n')
        L.append(f'- 樣本：{len(Y):,} 筆持股月、{Y.t.nunique()} 個月；低 β 組平均 β {lo.beta.mean():.2f}、高 β 組 {hi.beta.mean():.2f}')
        L.append('\n| 指標 | 低 β | 高 β | 低 − 高 |'); L.append('|---|---|---|---|')
        L.append(f'| (a) 左尾率（≤ {LT:.0%}） | {(lo.r <= LT).mean():.1%} | {(hi.r <= LT).mean():.1%} | {a * 100:+.1f}pt |')
        L.append(f'| (b) 右尾率（≥ +{RT:.0%}） | {(lo.r >= RT).mean():.1%} | {(hi.r >= RT).mean():.1%} | {b_ * 100:+.1f}pt |')
        L.append(f'| (c) 個股月平均 | {lo.r.mean():+.2%} | {hi.r.mean():+.2%} | {c_ * 100:+.2f}pt |')
        L.append(f'| 個股月中位數 | {lo.r.median():+.2%} | {hi.r.median():+.2%} | {(lo.r.median() - hi.r.median()) * 100:+.2f}pt |')
        L.append(f'| 含停損平均 | {lo.rs.mean():+.2%} | {hi.rs.mean():+.2%} | {(lo.rs.mean() - hi.rs.mean()) * 100:+.2f}pt |')
        L.append(f'| (d) 回檔月（{len(bad)} 個月）兩組等權 | {bad.lo.mean():+.2%} | {bad.hi.mean():+.2%} | {dd * 100:+.2f}pt（P＞0＝{p:.2f}） |')
        L.append(f'| 上漲月（{len(good)} 個月）兩組等權 | {good.lo.mean():+.2%} | {good.hi.mean():+.2%} | {(good.lo.mean() - good.hi.mean()) * 100:+.2f}pt |')
        L.append(f'| 全部月份兩組等權 | {M.lo.mean():+.2%} | {M.hi.mean():+.2%} | {M.dif.mean() * 100:+.2f}pt |')
        L.append(f'| 回檔月虧損占比 | {loss.lo / loss.sum():.0%} | {loss.hi / loss.sum():.0%} | |')
        for nm, g in (('多空點多頭換股', M[~M.bear.astype(bool)]), ('多空點空頭換股', M[M.bear.astype(bool)])):
            L.append(f'| {nm}（{len(g)} 個月；觀察） | {g.lo.mean():+.2%} | {g.hi.mean():+.2%} | {g.dif.mean() * 100:+.2f}pt |')
        return dict(a=a, b=b_, c=c_, d=dd, p=p)

    ex = analyze(X[X.odd], '探索集（奇數代碼，2005–2015）')
    nom = [ex['a'] <= -0.03, ex['b'] >= -0.02, ex['c'] >= -0.005, ex['d'] >= 0.03 and ex['p'] >= 0.8]
    L.append(f"\n- 提名條件 (a) ≤ −3pt／(b) ≥ −2pt／(c) ≥ −0.5pt／(d) ≥ +3pt 且 P ≥ 0.8：" + '／'.join('✓' if x else '✗' for x in nom))
    if all(nom):
        L.append('- **提名**，依登記進行確認集。\n')
        cf = analyze(X[~X.odd], '確認集（偶數代碼，2005–2015）')
        ok = [cf['a'] <= -0.015, cf['c'] >= -0.005, cf['d'] >= 0.015]
        res = '確認集通過' if all(ok) else '確認集失敗（結案）'
        L.append(f"\n- 確認條件 (a) ≤ −1.5pt／(c) ≥ −0.5pt／(d) ≥ +1.5pt：" + '／'.join('✓' if x else '✗' for x in ok) + f' → **{res}**')
        head = f'探索集提名；{res}'
    else:
        head = '探索集未提名（結案；確認集未開啟）'
        L.append(f'- **{head}**')
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
