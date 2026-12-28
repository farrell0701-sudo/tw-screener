"""O-206 補充（看過主表之後才加，只作解釋，不提名）
 ① 為什麼看圖覺得準：小時 K 的明顯轉折（前後各 5 根內最高／最低）附近 0.1% 內有沒有「還沒被突破的線」？真線 vs 假線。
 ② 日 K「第 1 次碰＋拒絕」兩段合併後對假線的差（主表 28 格中唯一兩段都偏正的新鮮線格，須當多重比較看）。"""
from txf_snr_fresh import *
from txf_snr_fresh import table
def life(b, lv):
    t, s, p = lv; C = b['C']; n = len(C); e = np.full(len(t), n)
    for k in range(len(t)):
        z = np.nonzero(s[k] * C[t[k] + 1:] > s[k] * p[k])[0]
        if len(z): e[k] = t[k] + 1 + z[0]
    return e
def near(b, lv, piv, tol):
    t, s, p = lv; e = life(b, lv); r = []
    for i, d in piv:
        px = b['H'][i] if d > 0 else b['L'][i]; r.append(((t < i) & (e >= i) & (s == d) & (np.abs(p / px - 1) <= tol)).any())
    return np.mean(r) * 100
X1 = load(2017, 2020, '2017-05-15', '2020-12-31', ('day', 'night')); X0 = load(2011, 2016, '2011-01-01', '2016-12-31', ('day',)); b = X1['H']; lv = levels(b); H, L = b['H'], b['L']; n = len(H); rng = np.random.default_rng(1)
piv = [(i, 1) for i in range(200, n - 6) if H[i] == H[i - 5:i + 6].max()] + [(i, -1) for i in range(200, n - 6) if L[i] == L[i - 5:i + 6].min()]; piv = [piv[k] for k in rng.choice(len(piv), 1200, False)]
for tol in (.0005, .001, .002): print(f'轉折 {len(piv)} 個，{tol:.2%} 內有同方向未突破的線：真線 {near(b, lv, piv, tol):.0f}%、假線 {np.mean([near(b, fake(b, lv, rng), piv, tol) for _ in range(3)]):.0f}%')
e = life(b, lv); q = rng.integers(500, n - 200, 2000); print('任一時刻，價格 ±0.5% 內還有效的線：中位', int(np.median([((lv[0] < i) & (e >= i) & (np.abs(lv[2] / b['C'][i] - 1) <= .005)).sum() for i in q])), '條')
A = []; Z = []
for x in (X1, X0):
    d = x['D']; l = levels(d); oi, od = ev(x, d, l); z = (oi[:, 1] == 1) & (oi[:, 2] == 1); A.append(od[z, 2]); r2 = np.random.default_rng(99); f = []
    for _ in range(2000): fi, fd = ev(x, d, fake(d, l, r2)); y = (fi[:, 1] == 1) & (fi[:, 2] == 1); f.append((fd[y, 2].sum(), y.sum()))
    Z.append(np.array(f))
a = np.concatenate(A); F_ = (Z[0] + Z[1]); fm = F_[:, 0] / F_[:, 1]; print(f'日 K 新鮮＋拒絕 兩段合併：{len(a)} 筆、勝率 {(a > 0).mean():.0%}、每筆毛 {a.mean():+.3f}%、假線 {fm.mean():+.3f}%、差 {a.mean() - fm.mean():+.3f}%、勝過 {(fm < a.mean()).mean():.1%} 的假線；t（每筆，未計重疊）{a.mean() / a.std() * len(a) ** .5:.2f}')
