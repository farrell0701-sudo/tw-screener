# 觀察 O-154：X1 主候選的獲利是不是靠每月幾檔飆股（使用者的看法）
# 事前寫定：飆股＝換股隔日開盤 → 下次換股隔日開盤 漲 ≥+20%（不扣成本）；名單與資料同 O-153（全部代碼、賣出日 2024-11-24 以前；名單 ≥4 檔）；股池＝同日 U、同樣剔除買不到者
#   「超額主要靠飆股」成立＝X1 − 股池 的超額中，≥+20% 這一段貢獻 > 50%，且兩期皆 > 50%
#   「真的是右尾」對照＝X1 與股池同樣拿掉最賺的同比例後，超額還剩多少（剩 <50% 才算靠飆股）
#   另報：每月飆股檔數分布、拿掉每月最賺 1／2／3 檔、隨機只買 5／10／15 檔 vs 全買的結果範圍（說明「買得到」的價值）
from pathlib import Path
s = Path(__file__).with_name('x1_list_halves.py').read_text(encoding='utf-8'); exec(s[:s.index("H = halves(D, 'R4')")].replace('__file__', repr(str(Path(__file__).resolve()))))
D = D[D.groupby('t').r.transform('size') >= 4].copy(); D['g'] = D.r + .0107; nx = dict(zip(X.rd[:-1], X.rd[1:])); P = []
for t in D.t.unique():
    e, z = t + 1, nx[t] + 1; a = np.nonzero(U[t] & X.V[e] & (X.OA[e] > 0) & ~X.LU[e] & ~X.OS[e])[0]; P.append(pd.DataFrame(dict(t=t, y=dt[t].year, g=np.where(X.OA[z, a] > 0, X.OA[z, a], X.Cf[z, a]) / X.OA[e, a] - 1)))
P = pd.concat(P, ignore_index=True).dropna(); M = lambda Z, f: Z.groupby('t').g.apply(f); eras = {'全部': (2005, 2024), '2005–15': (2005, 2015), '2016–24': (2016, 2024)}
n = D.groupby('t').size(); k = D.groupby('t').g.apply(lambda v: (v >= .2).sum()); kp = M(P, lambda v: (v >= .2).mean()); y = yr(k) if 'yr' in dir() else np.array([dt[i].year for i in k.index])
print(f'一、飆股（≥+20%）：{len(k)} 個月、名單 {n.mean():.1f} 檔；每月 {k.mean():.1f} 檔（占 {(k / n).mean():.1%}，股池 {kp.mean():.1%}）；0 檔 {(k == 0).mean():.0%}、1～2 檔 {((k > 0) & (k < 3)).mean():.0%}、3～5 檔 {((k > 2) & (k < 6)).mean():.0%}、≥6 檔 {(k > 5).mean():.0%}'); [print(f'   {q}：X1 {(k / n)[(y >= a) & (y <= b)].mean():.1%} vs 股池 {kp[(y >= a) & (y <= b)].mean():.1%}；0 檔月份 {(k == 0)[(y >= a) & (y <= b)].mean():.0%}') for q, (a, b) in eras.items() if q != '全部']
al = D.groupby('t').g.mean(); print('   依飆股檔數的名單月平均 %：', {q: f'{al[m].mean() * 100:+.2f}（{m.sum()} 月）' for q, m in (('0 檔', k == 0), ('1～2', (k > 0) & (k < 3)), ('3～5', (k > 2) & (k < 6)), ('≥6', k > 5))})
print('\n二、超額來自哪一段（每月等權；次數占比 X1／股池，貢獻點數）'); bk = [(-9, -.2), (-.2, -.1), (-.1, 0), (0, .1), (.1, .2), (.2, 9)]; nb = ('≤−20', '−20～−10', '−10～0', '0～10', '10～20', '≥20')
for q, (a, b) in eras.items():
    d1, p1 = D[D.y.between(a, b)], P[P.y.between(a, b)]; tot = d1.groupby('t').g.mean().mean() - p1.groupby('t').g.mean().mean(); o = []
    for (l, h), nm in zip(bk, nb):
        f = lambda Z: (Z.assign(c=np.where((Z.g > l) & (Z.g <= h) if l < .2 else Z.g > l, Z.g, 0), i=(Z.g > l) & (Z.g <= h)).groupby('t')[['c', 'i']].mean().mean()); u, v = f(d1), f(p1); o.append(f'{nm}：{u.i:.1%}／{v.i:.1%}，{(u.c - v.c) * 100:+.2f}')
    print(f'  {q} 超額 {tot * 100:+.2f} 點｜', '｜'.join(o))
print('\n三、同樣拿掉最賺的（每月）')
def cut(Z, fr): r = Z.groupby('t').g.rank(ascending=False, method='first'); m = Z.groupby('t').g.transform('size'); return Z[r > np.round(m * Z.t.map(fr))].groupby('t').g.mean()
for nm, fr in (('不拿掉', n * 0), ('最賺 1 檔', 1 / n), ('最賺 2 檔', 2 / n), ('最賺 3 檔', 3 / n), ('最賺 10%', n * 0 + .1), ('最賺 25%', n * 0 + .25)):
    a, b = cut(D, fr), cut(P, fr); v = a - b; yy = np.array([dt[i].year for i in v.index]); print(f'  {nm}：X1 {a.mean() * 100:+.2f}%（扣成本 {a.mean() * 100 - 1.07:+.2f}）、股池同比例 {b.mean() * 100:+.2f}%、超額 {ci(v)}；{v[yy <= 2015].mean() * 100:+.2f}／{v[yy > 2015].mean() * 100:+.2f}')
print('  反過來拿掉最賠的 10%：', *(f'{q} {(lambda Z: Z[Z.groupby("t").g.rank(method="first") > np.round(Z.groupby("t").g.transform("size") * .1)].groupby("t").g.mean().mean())(Z) * 100:+.2f}%' for q, Z in (('X1', D), ('股池', P))))
w = D.groupby('t').g.quantile([.1, .25, .5, .75, .9]).unstack().mean() - P.groupby('t').g.quantile([.1, .25, .5, .75, .9]).unstack().mean(); print('  同百分位 X1 − 股池（點）：', (w * 100).round(2).to_dict())
print('\n四、隨機只買幾檔（每月從名單抽、等權、1／max(檔數,10) 的現金規則、扣 1.07%、2,000 條）'); L = [v.to_numpy() - .0107 for _, v in D.groupby('t').g]; yrs = len(L) / 12
def sim(K, N=2000):
    out = np.zeros(N); sd = []
    for v in L:
        m = len(v); q = min(m, K); ix = np.argsort(rg.random((N, m)), 1)[:, :q]; w = q / max(q, 10) if K >= 10 else min(1, m / 10); r = v[ix].mean(1) * w; out += np.log1p(r); sd.append(r.std())
    return np.exp(out / yrs) - 1, np.mean(sd)
for K in (5, 10, 15, 999): c, sd = sim(K, 2000 if K < 999 else 5); print(f'  {"全買" if K == 999 else f"隨機 {K} 檔"}：年化中位 {np.median(c):.1%}、5～95% {np.percentile(c, 5):.1%}～{np.percentile(c, 95):.1%}；同月不同抽法標準差 {sd * 100:.1f} 點')
