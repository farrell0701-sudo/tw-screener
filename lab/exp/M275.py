# M-275：延長持有 X 時的汰弱訊號（W1～W6；訊號分析；奇數代碼 2005–2024）。
# 執行：python lab/core/run.py M-275
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M272, M120

HOLD = 6
WN = {'W1': 'W1 個股跌破 60 日均線', 'W2': 'W2 廣度降 ≥10pt 時最弱 30%', 'W3': 'W3 買進以來最弱 30%',
      'W4': 'W4 營收轉弱（R4 後半）', 'W5': 'W5 自高點回落 ≥20%', 'W6': 'W6 T_ld 掉到後半'}


def main():
    C = M272.Ctx(); S, d, B = C.S, C.d, C.B; rd = C.rd
    CA = np.asarray(B.F['CA'], np.float64); Cf, OA, V = S.Cf, S.OA, S.V
    R4 = M120.rev_factors()['R4 營收創高']; R4.columns = R4.columns.astype(str)
    ks = [k for k, t in enumerate(rd) if d[t] >= pd.Timestamp('2005-01-01') and k + HOLD < len(rd) and rd[k + HOLD] + 1 < S.TEND]
    cand = {}
    def cs(k):
        if k not in cand: cand[k] = S.cands(rd[k], 20.0)
        return cand[k]
    ma60 = pd.DataFrame(CA).rolling(60, min_periods=40).mean().to_numpy()
    def breadth(t):
        m = C.U[t] & np.isfinite(ma60[t]) & np.isfinite(CA[t]); return float((CA[t, m] > ma60[t, m]).mean())
    bcache, bench = {}, {}
    def bm(kk, h):
        if (kk, h) not in bench:
            t = rd[kk]; u = np.nonzero(C.U[t] & V[t + 1] & (OA[t + 1] > 0))[0]; r = C.fwd(kk, u, h)
            bench[(kk, h)] = np.nanmean(r) if r is not None else np.nan
        return bench[(kk, h)]
    def px_in(t, j):
        ok = V[t + 1, j] & (OA[t + 1, j] > 0); return np.where(ok, OA[t + 1, j], Cf[t, j])
    rows, newx = [], []
    first_k = min(ks)
    for kk in range(first_k + 1, max(ks) + HOLD):
        if kk >= len(rd) or rd[kk] + 1 >= S.TEND: break
        tc = rd[kk]; mo = d[tc].to_period('M') - 1
        r4 = R4.loc[mo].reindex(B.keys).to_numpy(np.float64) if mo in R4.index else np.full(B.N, np.nan)
        p4 = C.pct(r4, tc); pt = C.pct(C.Tr[tc].astype(np.float64), tc)
        br = breadth(tc); br0 = breadth(rd[kk - 1]); inX = np.zeros(B.N, bool); inX[cs(kk)] = True
        act = []
        for m in range(1, HOLD):
            k = kk - m
            if k not in ks: continue
            j = cs(k); j = j[C.odd[j] & V[rd[k] + 1, j] & (OA[rd[k] + 1, j] > 0)]
            if len(j) == 0: continue
            p0 = OA[rd[k] + 1, j]; since = Cf[tc, j] / p0 - 1
            peak = np.nanmax(Cf[rd[k] + 1:tc + 1, j], 0); dd = Cf[tc, j] / peak - 1
            pin = px_in(tc, j); e1 = C.exit_px(kk + 1, j); er = C.exit_px(k + HOLD, j)
            f1 = e1 / pin - 1; fr = er / pin - 1
            act.append(pd.DataFrame(dict(t=d[tc], k=k, m=m, j=j, since=since, dd=dd, f1raw=f1, f1=f1 - bm(kk, 1),
                                         fr=fr - bm(kk, HOLD - m), inX=inX[j], bear=bool(C.s2[tc - 1]),
                                         W1=CA[tc, j] < ma60[tc, j], W4=np.nan_to_num(p4[j], nan=0.0) < 0.5, W5=dd <= -0.20,
                                         W6=np.nan_to_num(pt[j], nan=0.0) < 0.5)))
        if not act: continue
        A = pd.concat(act, ignore_index=True)
        q = A.since.rank(pct=True); A['W3'] = q <= 0.30; A['W2'] = A.W3 & (br0 - br >= 0.10); A['brd'] = br0 - br
        rows.append(A)
        nj = cs(kk); nj = nj[C.odd[nj] & V[tc + 1, nj] & (OA[tc + 1, nj] > 0)]
        if len(nj):
            r = C.fwd(kk, nj, 1); newx.append((d[tc], np.nanmean(r) - bm(kk, 1)))
    Z = pd.concat(rows, ignore_index=True)
    NX = pd.Series(dict(newx))
    L = ['# M-275：延長持有 X 時的汰弱訊號（奇數代碼 2005–2024）\n']
    L.append('情境：每月 X 候選買進、最多持有 6 個月；檢查點＝之後第 1～5 個換股日收盤。超額＝個股 − 同期 U 等權。主要樣本＝檢查點時已不在當月 X 的持股。\n')
    L.append(f'- 檢查點持股紀錄 {len(Z):,} 筆（不在當月 X {int((~Z.inX).sum()):,}、仍在 X {int(Z.inX.sum()):,}）；同檢查點新選入 X 的 1 個月超額平均 {NX.mean() * 100:+.2f}pt（換股的機會成本參考）')
    L.append(f'- 主要樣本整體：1 個月超額 {Z[~Z.inX].f1.mean() * 100:+.2f}pt、剩餘期間 {Z[~Z.inX].fr.mean() * 100:+.2f}pt、1 個月原始報酬 {Z[~Z.inX].f1raw.mean() * 100:+.2f}%\n')
    nominated = []

    def block_p_neg(x, nb=2000, blk=12, seed=275):
        x = np.asarray(x); n = len(x); rng = np.random.default_rng(seed); k = int(np.ceil(n / blk)); out = []
        for _ in range(nb):
            st = rng.integers(0, n - blk + 1, k); idx = np.concatenate([np.arange(s, s + blk) for s in st])[:n]; out.append(x[idx].mean())
        return float((np.array(out) < 0).mean())

    def table(Y, name, judge):
        L.append(f'## {name}\n')
        L.append('| 訊號 | (e) 標記比例 | 標記 1 月超額 | 未標記 | (a) 差 | P(<0) | (b) 剩餘期間差 | (c) 飆股比例 標記／未標記 | (d) 左尾 標記／未標記 | 標記 1 月原始報酬 | 判讀 |')
        L.append('|' + '---|' * 11)
        for w, nm in WN.items():
            f, u = Y[Y[w]], Y[~Y[w]]
            if len(f) < 30: L.append(f'| {nm} | {Y[w].mean():.1%} | 樣本不足（{len(f)}） | | | | | | | | |'); continue
            a = f.f1.mean() - u.f1.mean(); b = f.fr.mean() - u.fr.mean()
            ser = Y.groupby('t').apply(lambda g: g[g[w]].f1.mean() - g[~g[w]].f1.mean() if g[w].any() and (~g[w]).any() else np.nan).dropna()
            p = block_p_neg(ser.values) if len(ser) > 24 else np.nan
            c1, c0 = (f.fr >= 0.20).mean(), (u.fr >= 0.20).mean(); d1, d0 = (f.f1 <= -0.15).mean(), (u.f1 <= -0.15).mean(); e = Y[w].mean()
            ok = a <= -0.01 and p >= 0.8 and b <= -0.02 and c1 <= c0 and 0.05 <= e <= 0.50
            if judge and ok: nominated.append((b, w))
            L.append(f'| {nm} | {e:.1%} | {f.f1.mean() * 100:+.2f}pt | {u.f1.mean() * 100:+.2f}pt | {a * 100:+.2f}pt | {p:.2f} | {b * 100:+.2f}pt | '
                     f'{c1:.1%}／{c0:.1%} | {d1:.1%}／{d0:.1%} | {f.f1raw.mean() * 100:+.2f}% | {"✓ 提名" if (judge and ok) else ""} |')
        L.append('')

    table(Z[~Z.inX], '一、主要樣本：已不在當月 X 的持股', True)
    table(Z[~Z.inX & ~Z.bear], '參考：主要樣本｜S2 多頭檢查點', False)
    table(Z[~Z.inX & Z.bear], '參考：主要樣本｜S2 空頭檢查點', False)
    table(Z[Z.inX], '參考：仍在當月 X 的持股', False)
    L.append('## 持有月數與剩餘報酬（主要樣本，不分訊號）\n')
    L.append('| 已持有月數 | 筆數 | 1 個月超額 | 剩餘期間超額 |'); L.append('|---|---|---|---|')
    for m, g in Z[~Z.inX].groupby('m'):
        L.append(f'| {m} | {len(g):,} | {g.f1.mean() * 100:+.2f}pt | {g.fr.mean() * 100:+.2f}pt |')
    # 訊號重疊
    Y = Z[~Z.inX]; ws = list(WN)
    L.append('\n## 訊號重疊（主要樣本；列被標記者中，同時被欄標記的比例）\n')
    L.append('| | ' + ' | '.join(ws) + ' |'); L.append('|' + '---|' * (len(ws) + 1))
    for a_ in ws:
        f = Y[Y[a_]]; L.append(f'| {a_} | ' + ' | '.join(f'{f[b_].mean():.0%}' if len(f) else '—' for b_ in ws) + ' |')
    nominated = [w for _, w in sorted(nominated)[:2]]
    head = '提名：' + ('、'.join(WN[w] for w in nominated) if nominated else '無')
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
