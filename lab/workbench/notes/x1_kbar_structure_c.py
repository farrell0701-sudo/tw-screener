"""O-208 第三段（看過主表後加；只作解釋與查證，不提名）
 ① 差一點過的「平均收盤位置／影線」：同年分五組的報酬、左右尾；控制波動後；換成前 20 日、換成對照股
 ② 分組改用「實際持有一期」的報酬，32 個特徵還是分不出嗎
 ③ 不是 K 線的話，贏家輸在哪：訊號當時的年增驚喜、訊號後兩次公布的年增驚喜（後者事後才知道）"""
import io, contextlib, sys
from x1_kbar_structure import *
import x1_kbar_structure_b as S
X1, Z1 = S.X.copy(), S.Z; F = S.F; g = X1.g.to_numpy(); auc = S.auc; yi = X1.y.to_numpy() - 2005; rng = np.random.default_rng(5); W = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(2000)])
def dif(v, a, b, y): f = lambda m: (np.bincount(y[m], v[m], 20), np.bincount(y[m], minlength=20)); (p, n), (q, k) = f(a), f(b); z = W @ p / np.maximum(W @ n, 1) - W @ q / np.maximum(W @ k, 1); h = lambda s: (p[s].sum() / n[s].sum() - q[s].sum() / k[s].sum()) * 100; return f'{h(slice(0, 20)):+.1f}（{np.quantile(z, .025) * 100:+.1f}～{np.quantile(z, .975) * 100:+.1f}；{h(slice(0, 11)):+.1f}／{h(slice(11, 20)):+.1f}）'
print('① 同年分五組（1 低～5 高），60 日超額％'); 
for nm, D in (('X1', X1), ('對照', Z1)):
    y = D.y.to_numpy() - 2005
    for f in ('收盤位置平均', '上影線占比', '下影線占比'):
        r = D[f] - np.poly1d(np.polyfit(np.log(D.atr), D[f], 1))(np.log(D.atr))
        for lab_, v in (('原始', D[f]), ('扣掉波動', r)):
            q = np.ceil(v.groupby(D.y).rank(pct=True) * 5).clip(1, 5).to_numpy(); x = D.x.to_numpy(); print(f'  {nm} {f} {lab_}：', '／'.join(f'{x[q == k].mean() * 100:+.1f}' for k in range(1, 6)), '｜5−1', dif(x, q == 5, q == 1, y), '｜≤−20%', '／'.join(f'{(D.r[q == k] <= -.2).mean():.0%}' for k in (1, 5)), '≥+30%', '／'.join(f'{(D.r[q == k] >= .3).mean():.0%}' for k in (1, 5)))
print('② 分組改用實際持有一期的報酬'); gh = S.grp(X1.持有一期.to_numpy()); a = pd.Series({f: auc(X1[f].to_numpy()[gh == 2], X1[f].to_numpy()[gh == 0]) for f in F}); a = a.reindex((a - .5).abs().sort_values(ascending=False).index); print('  偏離最大 5 個', a.head(5).round(3).to_dict(), '｜偏離 ≥0.05：', int(((a - .5).abs() >= .05).sum()), '｜收盤位置', round(a['收盤位置平均'], 3))
print('③ 年增驚喜：前25% vs 後25%'); nx = {a_: b_ for a_, b_ in zip(X.rd[:-1], X.rd[1:])}
for nm, fn in (('訊號當時', lambda t: t), ('下一次公布（事後）', lambda t: nx[t]), ('下下次公布（事後）', lambda t: nx[nx[t]])):
    v = np.array([SUR[fn(t), j] for t, j in zip(X1.t, X1.j)], float); k = np.isfinite(v); m = lambda q: f'{np.median(v[k & (g == q)]):+.2f}'; e = X1.y.to_numpy() <= 2015; A = lambda s: auc(v[k & s & (g == 2)], v[k & s & (g == 0)]); al = np.ones(len(v), bool); print(f'  {nm}：後25% {m(0)}、中間 {m(1)}、前25% {m(2)}｜AUC {A(al):.3f}（{A(e):.3f}／{A(~e):.3f}）')
v = np.array([[R4[nx[t], j], R4[nx[nx[t]], j]] for t, j in zip(X1.t, X1.j)], float); print('  之後兩次營收仍創高（R4 較訊號時上升）比例 後/中/前', [f'{np.nanmean((v[g == q, 1] > np.array([R4[t, j] for t, j in zip(X1.t[g == q], X1.j[g == q])]))):.0%}' for q in (0, 1, 2)])
# ④ 從 32 個特徵挑偏離最大的一個，純運氣能到多少（同一年內把贏輸標籤打亂 2,000 次）
Rk = X1[F].rank().to_numpy(); m2 = g != 1; Rk = pd.DataFrame(X1.loc[m2, F]).rank().to_numpy(); gg = (g[m2] == 2); yy = X1.y.to_numpy()[m2]; n1, n0 = gg.sum(), (~gg).sum(); f_ = lambda h: (Rk[h].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0); idx = [np.nonzero(yy == k)[0] for k in np.unique(yy)]; mx = []
for _ in range(2000):
    h = gg.copy()
    for i in idx: h[i] = rng.permutation(h[i])
    mx.append(np.abs(f_(h) - .5).max())
r_ = np.abs(f_(gg) - .5); print('④ 實際最大偏離', round(r_.max(), 3), F[int(r_.argmax())], '｜運氣最大值 中位／95%', np.quantile(mx, [.5, .95]).round(3), '｜p', round((np.array(mx) >= r_.max()).mean(), 3))
# ⑤ 上影線的補充：近 20 日 vs 前 40 日、每一等分的中位數
K60 = S.KX[:, :60]; rg = np.maximum(K60[:, :, 1] - K60[:, :, 2], 1e-9); us = (K60[:, :, 1] - np.maximum(K60[:, :, 0], K60[:, :, 3])) / rg; y = yi
for n, a in (('前40日', us[:, :40].mean(1)), ('近20日', us[:, 40:].mean(1)), ('60日', us.mean(1))):
    q = np.ceil(pd.Series(a, X1.index).groupby(X1.y).rank(pct=True) * 5).clip(1, 5).to_numpy(); print(f'⑤ 上影線 {n}：五組超額', '／'.join(f'{X1.x[q == k].mean() * 100:+.1f}' for k in range(1, 6)), '中位', '／'.join(f'{X1.x[q == k].median() * 100:+.1f}' for k in range(1, 6)), '｜5−1', dif(X1.x.to_numpy(), q == 5, q == 1, y), '去掉最好 1% 後 5−1', round((X1.x[(q == 5) & (X1.x < X1.x.quantile(.99))].mean() - X1.x[(q == 1) & (X1.x < X1.x.quantile(.99))].mean()) * 100, 1))
