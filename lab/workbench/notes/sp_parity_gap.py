# 觀察 O-174：L-311（SP近高）奇數 1.55 vs 偶數 0.83 的差距從哪來——運氣、少數訊號、還是針對奇數優化（使用者提問）
# 事前寫定（全部代碼、2007-01～2024-11-22；規則不變，只解釋；簡化逐日模擬同 O-127：半池 1／max(n,5)、來回 1.07%）：
#   1 運氣：隨機把全部股票切兩半 2,000 次；罕見度＝隨機差距絕對值 ≥ 實際的比例；>10% 視為「運氣可以解釋」
#   2 少數訊號：各半都拿掉貢獻最大的 k 檔（事後）；另把每筆平均報酬的奇偶差拆到最好 5%、中間 90%、最差 5%
#   3 針對奇數優化：隨機 500 次，用其中一半從所有「面向兩兩相交 ∩ 近高」裡挑平均超額最高的一組，看另一半縮水多少（＝挑選造成的高估）；只輸出整體統計
#   4 分層：股池 → 便宜 → SP → SP近高，每層奇偶差與罕見度
#   事前預期：主要是運氣＋少數大漲股；挑選高估存在但只占差距的一部分
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB / 'exp')); warnings.filterwarnings('ignore'); import L311 as Q
s_ = (LAB / 'workbench/notes/rev_sp_decompose.py').read_text(encoding='utf-8'); G = {'__file__': str(LAB / 'workbench/notes/rev_sp_decompose.py'), '__name__': 'o174'}; exec(s_[:s_.index('def res(a, b)')], G); U, DH, dt, rk, A2, y1, S12, LS, GP, dls, qi, d, X, FT = (G[k] for k in ('U', 'DH', 'dt', 'rk', 'A2', 'y1', 'S12', 'LS', 'GP', 'dls', 'qi', 'd', 'X', 'FT'))
par = np.asarray(d.parity) == 1; N = len(par); T = int(dt.searchsorted(pd.Timestamp(Q.END), side='right')); P = lambda v, k=2: f'{v * 100:+.{k}f}'; print('面向：', list(FT))
ms = [i for i in G['allm'] if dt[A2[i]] >= pd.Timestamp('2006-12-15') and i + 1 in A2 and A2[i + 1] + 1 < T]; yr = np.array([dt[A2[i] + 1].year for i in ms]); nM = len(ms); RT = np.full((nM, N), np.nan); MK = {}; PER = []; near = np.zeros((nM, N), bool); base = np.zeros((nM, N), bool); val3 = np.zeros((nM, N), bool); F3 = {k: np.zeros((nM, N), bool) for k in FT}
for q, i in enumerate(ms):
    a, u = A2[i], A2[i + 1]; ok = X.V[a + 1] & (X.OA[a + 1] > 0) & ~X.LU[a + 1] & ~X.OS[a + 1]; e = np.where(X.OA[u + 1] > 0, X.OA[u + 1], X.Cf[u + 1]); RT[q, ok] = e[ok] / X.OA[a + 1, ok] - 1
    j = np.nonzero(U[a] & np.isfinite(y1[i]))[0]; k = max([z for z in range(len(qi)) if dls[z] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); base[q, j] = True; val3[q, j] = rk(rk(LS[i, j]) + gp) > .67; near[q, j] = DH[a, j] >= -.05
    for n in FT: F3[n][q, j] = rk(FT[n][i, j]) > .67
base &= np.isfinite(RT); S3 = F3['年增驚喜']; SPm = base & val3 & S3; C = SPm & near; R0 = np.nan_to_num(RT)
for q, i in enumerate(ms): a, u = A2[i], A2[i + 1]; j = np.nonzero(C[q])[0]; o = X.OA[a + 1, j]; PER.append((j, np.vstack([X.Cf[a + 1:u + 1, j] / o, 1 + RT[q, j]]) if len(j) else np.ones((u - a + 1, 0))))
def sim(h, mn=5, i0=0, i1=None, drop=()):
    v, pk, mdd, w0 = 1., 1., 0., {}
    for j, g in PER[i0:i1]:
        m = h[j]; jj = j[m]; n = len(jj); w = 1 / max(n, mn); s = set(jj.tolist()); ch = len(s - w0.keys()) * w + sum(x for k, x in w0.items() if k not in s) + sum(abs(w - w0[k]) for k in s & w0.keys()); v *= 1 - ch * .00535
        c = v * (1 - n * w + w * g[:, m].sum(1)) if n else np.full(len(g), v); a = np.maximum.accumulate(np.r_[pk, c]); mdd = min(mdd, (c / a[1:] - 1).min()); pk = a[-1]; e = g[-1, m] * w; t_ = 1 - n * w + e.sum(); w0 = {int(k): x / t_ for k, x in zip(jj, e)}; v = c[-1]
    y = v ** (12 / len(PER[i0:i1])) - 1; return y, mdd, y / -mdd if mdd < 0 else np.nan
IX = {k: (int(np.nonzero(m)[0][0]), int(np.nonzero(m)[0][-1]) + 1) for k, m in (('2007–15', yr <= 2015), ('2016–20', (yr >= 2016) & (yr <= 2020)), ('2021–24', yr >= 2021), ('全期', yr > 0))}; rng = np.random.default_rng(174); H = rng.random((2000, N)) < .5; fm = lambda x: f'{x[0]:+.1%}／{x[1]:.1%}／{x[2]:.2f}'
print(f'\n1 運氣（{nM} 次換股；年化／回撤／Calmar）')
for k, (a, b) in IX.items():
    o, e, al = sim(par, 5, a, b), sim(~par, 5, a, b), sim(np.ones(N, bool), 10, a, b); Z = np.array([[*sim(h, 5, a, b), *sim(~h, 5, a, b)] for h in H]); D = np.abs(Z[:, :3] - Z[:, 3:]); r = lambda c: (D[:, c] >= abs(o[c] - e[c])).mean(); one = lambda c, x: (np.r_[Z[:, c], Z[:, c + 3]] <= x).mean()
    print(f'  {k}：奇 {fm(o)}｜偶 {fm(e)}｜全部 {fm(al)}；檔數 奇 {np.mean([par[j].sum() for j, _ in PER[a:b]]):.1f}、偶 {np.mean([(~par[j]).sum() for j, _ in PER[a:b]]):.1f}；年化差 {(o[0] - e[0]) * 100:+.0f} 點（罕見度 {r(0):.1%}）、回撤差 {(o[1] - e[1]) * 100:+.0f} 點（{r(1):.0%}）、Calmar 差 {o[2] - e[2]:+.2f}（{r(2):.1%}）；隨機半池 年化 5～95% {np.percentile(Z[:, 0], 5):+.0%}～{np.percentile(Z[:, 0], 95):+.0%}、Calmar {np.percentile(np.r_[Z[:, 2], Z[:, 5]], 5):.2f}～{np.percentile(np.r_[Z[:, 2], Z[:, 5]], 95):.2f}、中位 {np.median(np.r_[Z[:, 2], Z[:, 5]]):.2f}；奇在隨機半池的百分位 {one(2, o[2]):.0%}、偶 {one(2, e[2]):.0%}')
print('\n2 少數訊號'); ii, jj = np.nonzero(C); t = pd.DataFrame(dict(i=ii, j=jj, y=yr[ii], r=RT[ii, jj], odd=par[jj])); pool = np.array([R0[q, base[q]].mean() for q in range(nM)]); t['x'] = t.r - pool[t.i]; nh = t.groupby(['i', 'odd']).j.transform('size'); t['c'] = t.r / np.maximum(nh, 5)
for z, n in ((True, '奇'), (False, '偶')): g = t[t.odd == z]; print(f'  {n}：{len(g)} 筆、{g.j.nunique()} 檔；每筆平均 {P(g.r.mean())}、中位 {P(g.r.median())}、勝率 {(g.r > 0).mean():.0%}；≥+30% {(g.r >= .3).mean():.1%}、≥+50% {(g.r >= .5).mean():.1%}、≤−10% {(g.r <= -.1).mean():.1%}、≤−20% {(g.r <= -.2).mean():.1%}')
a_, b_ = np.sort(t.x[t.odd]), np.sort(t.x[~t.odd]); g = np.linspace(0, 1, 20001)[:-1] + 1 / 40000; df = np.quantile(a_, g) - np.quantile(b_, g); tot = df.mean(); print(f'  每筆平均超額差（奇 − 偶）{P(tot)} 點，來自：最好 1% {df[g >= .99].sum() / len(g) / tot:.0%}、最好 1～5% {df[(g >= .95) & (g < .99)].sum() / len(g) / tot:.0%}、5～25% {df[(g >= .75) & (g < .95)].sum() / len(g) / tot:.0%}、中間 50% {df[(g >= .25) & (g < .75)].sum() / len(g) / tot:.0%}、較差 25% {df[g < .25].sum() / len(g) / tot:.0%}')
sc = t.groupby(['odd', 'j']).c.sum()
for k in (0, 1, 3, 5, 10, 20):
    h1, h0 = par.copy(), ~par; 
    if k: h1[sc[True].nlargest(k).index] = False; h0[sc[False].nlargest(k).index] = False
    o, e, o1 = sim(h1), sim(h0), sim(h1); print(f'  各拿掉貢獻最大 {k} 檔：奇 {fm(o)}｜偶 {fm(e)}；年化差 {(o[0] - e[0]) * 100:+.1f} 點、Calmar 差 {o[2] - e[2]:+.2f}｜只拿掉奇數的：年化差 {(o[0] - sim(~par)[0]) * 100:+.1f}')
rs = t.sort_values('c', ascending=False); print('  逐筆：奇數前 10 筆合計貢獻', P(rs[rs.odd].c.head(10).sum(), 0), '點、偶數', P(rs[~rs.odd].c.head(10).sum(), 0), '點；全部貢獻 奇', P(t.c[t.odd].sum(), 0), '、偶', P(t.c[~t.odd].sum(), 0), '；最差 10 筆 奇', P(rs[rs.odd].c.tail(10).sum(), 0), '、偶', P(rs[~rs.odd].c.tail(10).sum(), 0))
print('  逐年 奇 − 偶（每筆平均，點）：' + '、'.join(f'{y}:{(q.r[q.odd].mean() - q.r[~q.odd].mean()) * 100:+.1f}' for y, q in t.groupby('y')))
print('\n4 分層：每月等權超額（減全部股池）奇、偶、差與罕見度（點／月）'); Hf = H.astype(np.float32); prev = None
def mon(M_, K): M_ = M_.astype(np.float32); return ((R0 * M_).astype(np.float32) @ K.T) / np.where((c := M_ @ K.T) >= 1, c, np.nan)
pv = pool[:, None]; L_ = {}
for n, M_ in (('股池', base), ('便宜', base & val3), ('驚喜', base & S3), ('SP', SPm), ('SP近高', C), ('近高（不管 SP）', base & near)):
    o, e = (np.nanmean(mon(M_, z[None].astype(np.float32)) - pv) for z in (par, ~par)); D = np.nanmean(mon(M_, Hf) - pv, 0) - np.nanmean(mon(M_, 1 - Hf) - pv, 0); L_[n] = (o, e, D); print(f'  {n}（每月 {M_.sum(1).mean():.0f} 檔）：奇 {P(o)}、偶 {P(e)}、差 {P(o - e)}（罕見度 {(np.abs(D) >= abs(o - e)).mean():.1%}；隨機差距標準差 {D.std() * 100:.2f}）')
print('\n3 針對一半優化會高估多少（500 次）'); Hs = Hf[:500]; keys = list(FT) + ['便宜']; F3['便宜'] = val3; res, nmz = [], []
for x in range(len(keys)):
    for y in range(x + 1, len(keys)):
        M_ = base & near & F3[keys[x]] & F3[keys[y]]
        if M_.sum(1).mean() < 10: continue
        res.append((np.nanmean(mon(M_, Hs) - pv, 0), np.nanmean(mon(M_, 1 - Hs) - pv, 0))); nmz.append(f'{keys[x]}＋{keys[y]}')
A_, B_ = (np.array([r[k] for r in res]) for k in (0, 1)); w = A_.argmax(0); c = np.arange(500); op = A_[w, c] - B_[w, c]; pick = pd.Series([nmz[k] for k in w]).value_counts(normalize=True); me = nmz.index('年增驚喜＋便宜') if '年增驚喜＋便宜' in nmz else None
print(f'  候選 {len(nmz)} 組；挑中那組在「挑選用的一半」平均每月 {P(A_[w, c].mean())}、在「沒看過的一半」{P(B_[w, c].mean())} → 平均高估 {P(op.mean())} 點／月（5～95% {P(np.percentile(op, 5))}～{P(np.percentile(op, 95))}）'); print('  常被挑中：' + '、'.join(f'{k} {v:.0%}' for k, v in pick.head(6).items()))
if me is not None: print(f'  「年增驚喜＋便宜」在所有候選中的名次：中位第 {np.median((A_ > A_[me]).sum(0)) + 1:.0f} 名；進前 5 名的比例 {((A_ > A_[me]).sum(0) < 5).mean():.0%}'); o, e, D = L_['SP近高']; print(f'  實際奇 − 偶 {P(o - e)} 點／月，其中挑選高估約 {P(op.mean())}（{op.mean() / (o - e):.0%}），扣掉後剩 {P(o - e - op.mean())} 屬運氣範圍（隨機差距標準差 {D.std() * 100:.2f}）'); print(f'  全部代碼的 SP近高 每月超額 {P(np.nanmean(mon(C, np.ones((1, N), np.float32)) - pv))}；扣掉一半高估後約 {P(np.nanmean(mon(C, np.ones((1, N), np.float32)) - pv) - op.mean() / 2)}')
# ── 補充（看過第一輪後的查證）：a 條件式高估——只看「會讓我們挑中 SP 的那些一半」；b 偶數 −33% 回撤是哪一段；c 組成；d 打折後的全部代碼水準
print('\n■ a 條件式高估（2,000 次）'); Hf2 = Hf; res2, nm2 = [], []
for x in range(len(keys)):
    for y in range(x + 1, len(keys)):
        M_ = base & F3[keys[x]] & F3[keys[y]]
        if M_.sum(1).mean() < 40: continue
        r2 = [np.nanmean(mon(M_, z) - pv, 0) for z in (Hs, 1 - Hs, par[None].astype(np.float32))]; res2.append(r2); nm2.append(f'{keys[x]}＋{keys[y]}')
i2 = nm2.index('年增驚喜＋便宜'); A2_, B2_, O2_ = (np.array([r[k] for r in res2]) for k in (0, 1, 2)); ro = int((O2_[:, 0] > O2_[i2, 0]).sum()) + 1; rk_ = (A2_ > A2_[i2]).sum(0) + 1; df2 = A2_[i2] - B2_[i2]; print(f'  SP 層（不加近高，候選 {len(nm2)} 組、每月 ≥40 檔）：SP 在奇數排第 {ro}；隨機一半的名次 中位 {np.median(rk_):.0f}')
for lim in sorted({ro, 3, 5}): m = rk_ <= lim; print(f'    名次 ≤{lim} 的一半（{m.mean():.0%}）：這一半 {P(A2_[i2][m].mean())}、另一半 {P(B2_[i2][m].mean())} → 高估 {P(df2[m].mean())} 點／月')
ro3 = None
if me is not None:
    Oo = np.array([np.nanmean(mon(base & near & F3[a_n] & F3[b_n], par[None].astype(np.float32)) - pv) for a_n, b_n in (z.split('＋') for z in nmz)]); ro3 = int((Oo > Oo[me]).sum()) + 1; r3 = (A_ > A_[me]).sum(0) + 1; d3 = A_[me] - B_[me]; print(f'  SP近高 層：在奇數排第 {ro3}／{len(nmz)}'); [print(f'    名次 ≤{lim} 的一半（{(r3 <= lim).mean():.0%}）：高估 {P(d3[r3 <= lim].mean())} 點／月') for lim in sorted({ro3, 5, 10})]
print('  減「自己那一半股池」後的奇 − 偶（點／月）：' + '、'.join(f'{n} {P((np.nanmean(mon(M_, par[None].astype(np.float32)) - mon(base, par[None].astype(np.float32)))) - (np.nanmean(mon(M_, (~par)[None].astype(np.float32)) - mon(base, (~par)[None].astype(np.float32)))))}' for n, M_ in (('便宜', base & val3), ('驚喜', base & S3), ('SP', SPm), ('SP近高', C))))
print('\n■ b 回撤')
def curve(h, mn=5):
    v, o, w0 = 1., [], {}
    for q, (j, g) in enumerate(PER): m = h[j]; n = int(m.sum()); w = 1 / max(n, mn); s = set(j[m].tolist()); ch = len(s - w0.keys()) * w + sum(x for k, x in w0.items() if k not in s) + sum(abs(w - w0[k]) for k in s & w0.keys()); v *= 1 - ch * .00535; c = v * (1 - n * w + w * g[:, m].sum(1)) if n else np.full(len(g), v); e = g[-1, m] * w; t_ = 1 - n * w + e.sum(); w0 = {int(k): x / t_ for k, x in zip(j[m], e)}; a, u = A2[ms[q]], A2[ms[q] + 1]; o.append(pd.Series(c[:-1], dt[a + 1:u + 1])); v = c[-1]
    return pd.concat(o)
co, ce = curve(par), curve(~par); cnt = lambda h: pd.Series([int(h[j].sum()) for j, _ in PER], [dt[A2[i] + 1] for i in ms])
for n, c, h in (('偶', ce, ~par), ('奇', co, par)):
    w = c / c.cummax() - 1; used = pd.Series(False, w.index)
    for _ in range(3): e = w.where(~used, 0).idxmin(); s0 = c[:e].idxmax(); bk = c[e:][c[e:] >= c[s0]]; z = bk.index[0] if len(bk) else c.index[-1]; used[s0:z] = True; k_ = cnt(h)[s0:e]; print(f'  {n} {s0.date()}→{e.date()}（回前高 {z.date()}）{w[e]:.1%}；這段平均 {k_.mean():.1f} 檔（<5 檔 {(k_ < 5).mean():.0%}）；同期 奇 {co[e] / co[s0] - 1:+.0%}、偶 {ce[e] / ce[s0] - 1:+.0%}')
for y0 in (2016,): m = ce.index.year >= y0; f = lambda c: (lambda q: (q.iloc[-1] / q.iloc[0]) ** (252 / len(q)) - 1)(c[m]); g_ = lambda c: (lambda q: (q / q.cummax() - 1).min())(c[m]); print(f'  {y0} 年以後：奇 {f(co):+.1%}／{g_(co):.1%}、偶 {f(ce):+.1%}／{g_(ce):.1%}')
a, b = IX['2016–20'][0], IX['2021–24'][1]; o, e = sim(par, 5, a, b), sim(~par, 5, a, b); Z = np.array([[*sim(h, 5, a, b), *sim(~h, 5, a, b)] for h in H]); D = np.abs(Z[:, :3] - Z[:, 3:]); print(f'  2016–24 合併：奇 {fm(o)}、偶 {fm(e)}；罕見度 年化 {(D[:, 0] >= abs(o[0] - e[0])).mean():.1%}、Calmar {(D[:, 2] >= abs(o[2] - e[2])).mean():.0%}；隨機半池 Calmar 中位 {np.median(np.r_[Z[:, 2], Z[:, 5]]):.2f}、全部代碼 {sim(np.ones(N, bool), 10, a, b)[2]:.2f}')
print('\n■ c 組成（SP近高）'); at, am = np.asarray(G['f_']('atrp', n=20)), np.asarray(G['f_']('amt', n=20)) / 1e8; ind = np.asarray(d.industry, dtype=object); aq = np.array([A2[i] for i in ms])
for z, n in ((par, '奇'), (~par, '偶')): m = z[jj]; vc = pd.Series(ind[jj[m]]).value_counts(normalize=True).head(5); print(f'  {n}：ATR% {np.nanmedian(at[aq[ii[m]], jj[m]]):.2%}、日成交額 {np.nanmedian(am[aq[ii[m]], jj[m]]):.2f} 億；產業 ' + '、'.join(f'{k} {v:.0%}' for k, v in vc.items()))
t['ind'] = ind[t.j]; w_ = t.groupby('ind').r.mean(); mixe = sum((t[t.odd].ind.value_counts(normalize=True).reindex(w_.index).fillna(0) - t[~t.odd].ind.value_counts(normalize=True).reindex(w_.index).fillna(0)) * w_); print(f'  產業比重不同造成的差 {P(mixe)} 點／筆（全部差 {P(t.r[t.odd].mean() - t.r[~t.odd].mean())}）')
print('\n■ d 打折後的全部代碼（每檔每月報酬扣 δ，全期／2016–24）'); allh = np.ones(N, bool); keep = PER
for dl in (0, .001, .002, .003): PER = [(j, g - dl * np.linspace(0, 1, len(g))[:, None]) for j, g in keep]; print(f'  δ {dl * 100:.1f} 點／月：{fm(sim(allh, 10))}｜{fm(sim(allh, 10, a, b))}')
print('\n■ e 偶數 2007-07～2009-04 回撤由誰造成'); PER = keep; m = np.array([pd.Timestamp('2007-07-01') <= dt[A2[i] + 1] <= pd.Timestamp('2009-04-14') for i in ms]); q = t[m[t.i] & ~t.odd].sort_values('c'); print(f'  {int(m.sum())} 次換股、{len(q)} 筆、{q.j.nunique()} 檔；0 檔的月份 {sum(int((~par)[PER[i][0]].sum()) == 0 for i in np.nonzero(m)[0])}；總貢獻 {P(q.c.sum(), 1)} 點，最差 5 筆 {P(q.c.head(5).sum(), 1)} 點（單筆跌幅 ' + '、'.join(f'{v:.0%}' for v in q.r.head(5)) + '）'); qo = t[m[t.i] & t.odd]; print(f'  同期奇數 {len(qo)} 筆、總貢獻 {P(qo.c.sum(), 1)} 點')
S0 = pd.Timestamp('2010-01-01'); a0 = int(np.argmax([dt[A2[i] + 1] >= S0 for i in ms])); print(f'  從 2010 年算起：奇 {fm(sim(par, 5, a0))}、偶 {fm(sim(~par, 5, a0))}、全部 {fm(sim(allh, 10, a0))}'); Z = np.array([[*sim(h, 5, a0), *sim(~h, 5, a0)] for h in H[:1000]]); D = np.abs(Z[:, :3] - Z[:, 3:]); o, e = sim(par, 5, a0), sim(~par, 5, a0); print(f'  罕見度 年化 {(D[:, 0] >= abs(o[0] - e[0])).mean():.1%}、Calmar {(D[:, 2] >= abs(o[2] - e[2])).mean():.1%}')
