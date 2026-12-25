# 觀察 O-146（奇數）：X1 在月底月初（換股後第 11～15 日）特別強，是不是市場在期待下個月營收也會好（使用者假說）
# 事前寫定的檢驗（沿用 O-133／O-144 口徑；全部不扣成本，因為只問「錢在哪幾天出現、給了誰」）：
#   時段以「次月第一個交易日＝0」對齊：A 換股後～−6、B −5～−1（月底、沒人公布）、C 0～+4（月初、早公布的已有消息）、D +5～下次換股日（多數公布）
#   對照 G＝同樣貼高（離 250 日高 ≤5% ∩ W%R50 <20）但營收不在前 10%；U＝可交易池等權
#   ①期待營收：X1 − G 在 B 段 > 0、按期抽樣 95% 不含 0、兩期同號，且每日幅度大於 A 段
#   ②期待得準：X1 名單中下月營收「好」（下月年增驚喜在名單內前半；另用下月仍在營收前 10%）− 「不好」，在 B 段就 > 0、95% 不含 0
#   ③期待 vs 消息：②的差距主要出現在 B，而不是 C、D
#   ④持續性：這個月好 → 下個月好 的機率比一般股高多少（期待有沒有道理）
#   資料：奇數、換股日 2005-01 起、整段在 2024-11-24 以前結束
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
from M494 import setup
d, B, X, dt, SUR, wb = setup(); U, R4, DH, WR = np.asarray(B.get('U'), bool), np.asarray(B.get('R4M'), float), np.asarray(B.get('DHC250'), float), np.asarray(B.get('WR50'), float); odd = np.asarray(d.parity) == 1; Cf, V = np.asarray(X.Cf, float), np.asarray(X.V, bool)
R = np.full_like(Cf, np.nan); R[1:] = np.clip(np.log(Cf[1:] / Cf[:-1]), -.11, .11); T9 = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right')); ym = np.asarray(dt.year) * 12 + np.asarray(dt.month)
rd = [t for t in X.rd if dt[t] >= pd.Timestamp('2005-01-01')]; pairs = [(t, u) for t, u in zip(rd, rd[1:]) if u + 1 < T9]; WN = ('A 換股後～月底前6日', 'B 月底5日', 'C 月初5日', 'D 月初第6日～換股')
def top(t): j = np.nonzero(U[t] & np.isfinite(R4[t]))[0]; m = np.zeros(d.N, bool); m[j[R4[t, j] >= np.quantile(R4[t, j], .9)]] = True; return m
rows, stk, days = [], [], []
for t, u in pairs:
    z = t + int(np.argmax(ym[t:u + 1] > ym[t])); seg = [(t + 1, z - 6), (z - 5, z - 1), (z, z + 4), (z + 5, u)]
    if seg[0][1] < seg[0][0] or z + 4 > u: continue                                              # D 段可為空（連假），該段記缺值
    x = X.lists(t); x = x[odd[x]]; pt, pu = top(t), top(u); g = np.nonzero(U[t] & odd & (DH[t] >= -.05) & (WR[t] < 20) & ~pt & np.isfinite(R4[t]))[0]; a = np.nonzero(U[t] & odd)[0]
    if len(x) < 2 or len(g) < 5: continue
    q = dict(t=t, y=dt[t].year, nx=len(x), ng=len(g))
    for w, (i, k) in enumerate(seg): q |= {f'n{w}': k - i + 1, **{f'{nm}{w}': np.nansum(R[i:k + 1, s], 0).mean() if k >= i else np.nan for nm, s in (('x', x), ('g', g), ('u', a))}}
    rows.append(q); s1 = SUR[u, x]; G_ = SUR[u, g]
    D = pd.DataFrame({'t': t, 'y': dt[t].year, 'j': x, 'sur1': s1, 'sur0': SUR[t, x], 'stay': pu[x], **{f'w{w}': np.nansum(R[i:k + 1, x], 0) if k >= i else np.nan for w, (i, k) in enumerate(seg)}}); D['good'] = np.where(np.isfinite(s1), D.sur1.rank(pct=True) > .5, np.nan); stk.append(D)
    D2 = pd.DataFrame({'t': t, 'y': dt[t].year, 'j': g, 'sur1': G_, 'sur0': SUR[t, g], **{f'w{w}': np.nansum(R[i:k + 1, g], 0) if k >= i else np.nan for w, (i, k) in enumerate(seg)}}); D2['good'] = np.where(np.isfinite(G_), D2.sur1.rank(pct=True) > .5, np.nan); D2['grp'] = 1; stk.append(D2)
    for k in range(-12, 13):
        if t < z + k <= u: days.append((k, dt[t].year, np.nanmean(R[z + k, x]), np.nanmean(R[z + k, g]), np.nanmean(R[z + k, a])))
F = pd.DataFrame(rows); S = pd.concat(stk, ignore_index=True); S1, S0 = S[S.grp.isna()], S[S.grp == 1]; rg = np.random.default_rng(2)
def ci(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; z = rg.choice(v, (4000, len(v))).mean(1); return f'{v.mean() * 100:+.2f}（{np.percentile(z, 2.5) * 100:+.2f}～{np.percentile(z, 97.5) * 100:+.2f}）'
two = lambda v, y: f'{np.nanmean(v[y <= 2015]) * 100:+.2f}／{np.nanmean(v[y > 2015]) * 100:+.2f}'
print(f'{len(F)} 期、X1 每期 {F.nx.mean():.1f} 檔、同樣貼高但營收不突出 G {F.ng.mean():.0f} 檔'); print('\n一、各時段（每期累計 %；兩期）')
for w, n in enumerate(WN): v = F[f'x{w}'] - F[f'g{w}']; m = F[f'g{w}'] - F[f'u{w}']; print(f'{n}（平均 {F[f"n{w}"].mean():.1f} 日）：X1 {ci(F[f"x{w}"])}、G {ci(F[f"g{w}"])}、U {ci(F[f"u{w}"])}｜X1 − G {ci(v)}；{two(v, F.y)}；每日 {(v / F[f"n{w}"]).mean() * 1e4:+.1f} bp｜G − U {ci(m)}')
print('B − A 每日差（X1 − G）', ci((F.x1 - F.g1) / F.n1 - (F.x0 - F.g0) / F.n0), '；U 自己 B、C 每日 bp', f'{(F.u1 / F.n1).mean() * 1e4:+.0f}、{(F.u2 / F.n2).mean() * 1e4:+.0f} vs A、D {(F.u0 / F.n0).mean() * 1e4:+.0f}、{(F.u3 / F.n3).mean() * 1e4:+.0f}')
Q = pd.DataFrame(days, columns=['k', 'y', 'x', 'g', 'u']); z = Q.groupby('k')[['x', 'g', 'u']].mean() * 1e4; print('\n二、逐日 bp（0＝次月第一個交易日）'); print(z.round(0).astype(int).T.to_string())
print('\n三、下月營收好 vs 不好（同一期名單內相減；好＝下月年增驚喜在前半／下月仍在營收前 10%）')
def diff(D, c, w): a = D[D[c] == 1].groupby('t')[f'w{w}'].mean() - D[D[c] == 0].groupby('t')[f'w{w}'].mean(); a = a.dropna(); y = np.array([dt[i].year for i in a.index]); return f'{ci(a)}；{two(a.to_numpy(), y)}'
for nm, D, c in (('X1・下月驚喜高 − 低', S1, 'good'), ('X1・下月仍在前 10% − 掉出', S1.assign(stay=S1.stay.astype(float)), 'stay'), ('G（營收不突出）・下月驚喜高 − 低', S0, 'good')): print(nm); [print(f'   {n}：{diff(D, c, w)}') for w, n in enumerate(WN)]
print('\n四、持續性'); st = [(pt := top(t), top(u), U[u]) for t, u in pairs]; o = lambda a, b, c: (a & b & odd).sum() / max((a & c & odd).sum(), 1); print(f'這月在前 10% → 下月仍在 {np.mean([o(a, b, c) for a, b, c in st]):.0%}；這月不在 → 下月進入 {np.mean([o(~a, b, c) for a, b, c in st]):.0%}；X1 名單 → 下月仍在 {S1.stay.mean():.0%}')
c1 = []; 
for t, u in pairs: j = np.nonzero(U[t] & odd & np.isfinite(SUR[t]) & np.isfinite(SUR[u]))[0]; c1.append(pd.Series(SUR[t, j]).corr(pd.Series(SUR[u, j]), method='spearman'))
print(f'年增驚喜 這月 vs 下月 排名相關 {np.mean(c1):+.2f}')
print('\n三之二、扣掉這個月已知的驚喜（下月驚喜百分位對本月驚喜百分位迴歸取殘差；每 1 個標準差對應的 %，按期平均）')
def resid(D, w):
    o = {}
    for t, v in D.dropna(subset=['sur1', 'sur0', f'w{w}']).groupby('t'):
        if len(v) < 6: continue
        a, b = v.sur1.rank(pct=True), v.sur0.rank(pct=True); e = a - np.polyval(np.polyfit(b, a, 1), b); e = (e - e.mean()) / e.std(ddof=0) if e.std() > 1e-9 else e * 0; y = v[f'w{w}'] - v[f'w{w}'].mean(); c = np.polyfit(b, y, 1); o[t] = (float((e * (y - np.polyval(c, b))).mean()), float(((b - b.mean()) / max(b.std(ddof=0), 1e-9) * y).mean()))
    return pd.DataFrame(o, index=['new', 'known']).T
for nm, D in (('X1', S1), ('G', S0)):
    print(nm)
    for w, n in enumerate(WN): v = resid(D, w); y = np.array([dt[i].year for i in v.index]); print(f'   {n}：下月「意外」的好 {ci(v.new)}；{two(v.new.to_numpy(), y)}｜本月已知的好 {ci(v.known)}；{two(v.known.to_numpy(), y)}（{len(v)} 期）')
print('\n五、哪一段漲得多，能不能看出下月營收會好（X1 名單內，漲幅前半 vs 後半，下月驚喜高的比例 %）')
for w, n in enumerate(WN): h = S1.dropna(subset=['good', f'w{w}']); p = h.good.groupby(h.groupby('t')[f'w{w}'].rank(pct=True) > .5).mean() * 100; print(f'   {n}：{p.loc[True]:.0f} vs {p.loc[False]:.0f}')
import json; print('CHART', json.dumps({c: [round(float(v), 1) for v in z[c]] for c in z}), list(z.index))
print('\n六、（使用者追問）月底 5 日漲得多的，之後到換股有沒有比較好；標準：漲多半 − 漲少半，C＋D 段 95% 不含 0 且兩期同號')
for nm, D in (('X1 名單', S1), ('G 同樣貼高、營收不突出', S0)):
    H = D.copy(); H['cd'] = H.w2 + H.w3.fillna(0); H['rk'] = H.groupby('t').w1.rank(pct=True); H['hi'] = H.rk > .5; H['n'] = H.groupby('t').j.transform('size'); H = H[H.n >= 4]
    def dd_(a, b, c): v = (H[a].groupby(H.t)[c].mean() - H[b].groupby(H.t)[c].mean()).dropna(); y = np.array([dt[i].year for i in v.index]); return f'{ci(v)}；{two(v.to_numpy(), y)}（{len(v)} 期）'
    per = lambda m, c: H[m].groupby('t')[c].mean().mean() * 100; e = lambda m: f'月底5日 {per(m, "w1"):+.2f}、月初5日 {per(m, "w2"):+.2f}、第6日～換股 {per(m, "w3"):+.2f}、月初到換股合計 {per(m, "cd"):+.2f}；合計 ≤−10% {(H.cd[m] <= np.log(.9)).mean():.1%}、≥+10% {(H.cd[m] >= np.log(1.1)).mean():.1%}；下月驚喜高 {H.good[m].mean():.0%}'
    print(f'\\n{nm}'.replace('\\n', '\n')); print('  漲多半：', e(H.hi)); print('  漲少半：', e(~H.hi)); print('  漲多 − 漲少：月初5日', dd_(H.hi, ~H.hi, 'w2'), '｜第6日～換股', dd_(H.hi, ~H.hi, 'w3'), '｜合計', dd_(H.hi, ~H.hi, 'cd')); T1, T3 = H.rk > 2 / 3, H.rk <= 1 / 3; print('  前 1/3 − 後 1/3 合計', dd_(T1, T3, 'cd'))
    g1, g0 = H.good == 1, H.good == 0; print('  2×2（月初到換股合計，每期平均 %｜筆數占比）：', '；'.join(f'{a}{b} {per(p & q, "cd"):+.2f}｜{(p & q).sum() / (g1 | g0).sum():.0%}' for a, p in (('漲多・', H.hi), ('漲少・', ~H.hi)) for b, q in (('猜對（下月好）' if a[1] == '多' else '下月好', g1), ('猜錯（下月不好）' if a[1] == '多' else '下月不好', g0))))
    print('  漲多半內 下月好 − 不好 合計', dd_(H.hi & g1, H.hi & g0, 'cd'), '｜漲少半內', dd_(~H.hi & g1, ~H.hi & g0, 'cd'))
