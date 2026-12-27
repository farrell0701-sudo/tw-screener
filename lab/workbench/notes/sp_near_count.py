# 觀察 O-170：SP近高 每月檔數、低於 10 檔的月份有多少、表現如何（使用者提問）
# 事前寫定：
#   檔數＝全部代碼（SP 排名在全部 U 內算，＝實際會買到的名單；檔數不含報酬資訊）；報酬只用名單中的奇數代碼，減奇數股池等權
#   每月 a＝次月 10 日前最後交易日、a+1 開盤買、下月 a+1 開盤換（附 50 日）；2007～2024-11-24、排除 2013～2014
#   比較 <10 檔 vs ≥10 檔：①SP近高 本身報酬、贏股池 ②同月股池、大盤 ③之前 60 日大盤 ④組合口徑：每檔 1/10 留現金 vs 全部資金平均買滿 vs 同月不近高的 SP 股（能不能拿來補滿）
#   「有差異」＝90%（年區塊）不含 0 且兩期同號；事前預期（先反駁）：低檔數多在大跌後，股池絕對報酬不一定差（反彈），所以留現金是減波動、不是多賺；低檔數月份贏股池幅度和平常差不多
from pathlib import Path
s0 = Path(__file__).with_name('sp_what_it_earns.py').read_text(encoding='utf-8'); exec(s0[:s0.index("rows, DEC, SQ")]); rng = np.random.default_rng(170); P = lambda v: f'{v * 100:+.1f}'; o = []
for i in allm:
    a, b_ = A2[i], A2.get(i + 1); yr = dt[a].year
    if yr < 2007 or yr in (2013, 2014) or b_ is None or b_ + 1 >= T: continue
    j = np.nonzero(U[a] & np.isfinite(y1[i]))[0]; k = max([q for q in range(len(qi)) if dls[q] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); sp = (rk(rk(LS[i, j]) + gp) > .67) & (rk(S_[i, j]) > .67); nr = DH[a, j] >= -.05; ok = X.V[a + 1] & (X.OA[a + 1] > 0) & ~X.LU[a + 1] & ~X.OS[a + 1]
    s, f = j[sp & nr & ok[j]], j[sp & ~nr & ok[j] & odd[j]]; so = s[odd[s]]; uo = np.nonzero(U[a] & odd & ok)[0]; g = lambda v, e: np.nanmean(op(e, v) / op(a + 1, v) - 1) if len(v) and e < T else np.nan
    o.append(dict(i=i, a=a, y=yr, m=str(mi[i + 1]), n=len(s), no=len(so), nsp=int(sp.sum()), nearU=np.nanmean(DH[a, np.nonzero(U[a])[0]] >= -.05), r=g(so, b_ + 1), r50=g(so, a + 51), u=g(uo, b_ + 1), u50=g(uo, a + 51), f=g(f, b_ + 1), mk=pt[b_ + 1] / pt[a + 1] - 1, p60=px[a] / px[a - 60] - 1, bull=px[a - 1] > ma[a - 1]))
M = pd.DataFrame(o).set_index('a'); M['e'], M['e50'], M['fe'] = M.r - M.u, M.r50 - M.u50, M.f - M.u; M['w'] = (M.n / 10).clip(upper=1); M['cash'] = M.w * M.r.fillna(0); M['full'] = M.r.fillna(0)
def bs(v, y): z = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); Z = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([Z[ix].sum(0) for ix in rng.integers(0, len(Z), (4000, len(Z)))]); w = w[:, 0] / w[:, 1]; return z.v.mean(), *np.percentile(w, [5, 95]), z.v[z.y <= 2015].mean(), z.v[z.y > 2015].mean()
fm = lambda b: f'{P(b[0])}（{P(b[1])}～{P(b[2])}；{P(b[3])}／{P(b[4])}）'
def two(c, m1, m0): ys = np.array(sorted(M.y.unique())); A_ = np.array([[M[c][m1 & (M.y == y)].sum(), (m1 & (M.y == y) & M[c].notna()).sum(), M[c][m0 & (M.y == y)].sum(), (m0 & (M.y == y) & M[c].notna()).sum()] for y in ys]); z = np.array([A_[ix].sum(0) for ix in rng.integers(0, len(ys), (4000, len(ys)))]); z = z[(z[:, 1] > 0) & (z[:, 3] > 0)]; w = z[:, 0] / z[:, 1] - z[:, 2] / z[:, 3]; return M[c][m1].mean() - M[c][m0].mean(), *np.percentile(w, [5, 95]), *[M[c][m1 & k].mean() - M[c][m0 & k].mean() for k in (M.y <= 2015, M.y > 2015)]
E1, E2 = M.y <= 2015, M.y > 2015; print(f'{len(M)} 個月；每月檔數 平均 {M.n.mean():.1f}、中位 {M.n.median():.0f}、最少 {M.n.min()}、最多 {M.n.max()}；兩期 {M.n[E1].mean():.1f}／{M.n[E2].mean():.1f}；全部 SP 平均 {M.nsp.mean():.0f}')
for t in (3, 5, 10, 15, 20): print(f'  <{t} 檔：{(M.n < t).sum()} 個月（{(M.n < t).mean():.0%}；兩期 {(M.n[E1] < t).mean():.0%}／{(M.n[E2] < t).mean():.0%}）', end='')
print('\n  0 檔：', (M.n == 0).sum(), '個月'); print('  每年 平均檔數（<10 檔的月數）：' + '、'.join(f'{y}:{g.n.mean():.0f}（{(g.n < 10).sum()}）' for y, g in M.groupby('y')))
lo = M.n < 10; seg = ((lo != lo.shift()) | (M.i.diff() != 1)).cumsum(); print('  <10 檔的連續段：' + '、'.join(f'{g.m.iloc[0]}～{g.m.iloc[-1]}（{len(g)} 月，{g.n.min()}～{g.n.max()} 檔）' for _, g in M[lo].groupby(seg)))
print('\n各檔數區間的下一個月（點；贏股池括號＝90%、兩期）')
G = (('0～4 檔', M.n < 5), ('5～9 檔', (M.n >= 5) & lo), ('<10 檔 合計', lo), ('10～19 檔', (M.n >= 10) & (M.n < 20)), ('20～39 檔', (M.n >= 20) & (M.n < 40)), ('≥40 檔', M.n >= 40), ('≥10 檔 合計', ~lo))
for n, m in G: q = M[m]; print(f'  {n}（{len(q)} 月，有奇數股可量 {q.r.notna().sum()}）：SP近高 {P(q.r.mean())}、贏股池 {fm(bs(q.e, q.y))}、贏的月份 {(q.e.dropna() > 0).mean():.0%}｜50 日 贏股池 {fm(bs(q.e50, q.y))}｜股池 {P(q.u.mean())}、大盤 {P(q.mk.mean())}（下跌月 {(q.mk < 0).mean():.0%}）｜之前 60 日大盤 {P(q.p60.mean())}、200 日線下 {(~q.bull).mean():.0%}｜不近高 SP 贏股池 {fm(bs(q.fe, q.y))}')
print('  <10 − ≥10：' + '、'.join(f'{n} {fm(z)}{"★" if z[1] * z[2] > 0 and z[3] * z[4] > 0 else ""}' for c, n in (('r', 'SP近高 報酬'), ('e', '贏股池'), ('u', '股池'), ('mk', '大盤')) for z in [two(c, lo, ~lo)]))
q = M[lo]; print(f'\n<10 檔月份的三種做法（每月平均／標準差／最差月／累乘）：每檔 1/10 留現金 {P(q.cash.mean())}／{q.cash.std() * 100:.1f}／{P(q.cash.min())}／{P((1 + q.cash).prod() - 1)}；全部資金買滿 {P(q.full.mean())}／{q.full.std() * 100:.1f}／{P(q.full.min())}／{P((1 + q.full).prod() - 1)}；股池 {P(q.u.mean())}／{q.u.std() * 100:.1f}／{P(q.u.min())}／{P((1 + q.u).prod() - 1)}；大盤 {P(q.mk.mean())}／{q.mk.std() * 100:.1f}／{P(q.mk.min())}／{P((1 + q.mk).prod() - 1)}；平均投入 {q.w.mean():.0%}')
nl = q[q.y == 2008]; print(f'  其中 2008 年（{len(nl)} 月、平均 {nl.n.mean():.0f} 檔、投入 {nl.w.mean():.0%}）：留現金累計 {P((1 + nl.cash).prod() - 1)}、買滿 {P((1 + nl.full).prod() - 1)}、股池 {P((1 + nl.u).prod() - 1)}、大盤 {P((1 + nl.mk).prod() - 1)}；去掉 2008～2009：留現金 {P((x := q[~q.y.isin([2008, 2009])]).cash.mean())}、買滿 {P(x.full.mean())}、股池 {P(x.u.mean())}、贏股池 {fm(bs(x.e, x.y))}（{len(x)} 月）')
print('  逐月：' + '、'.join(f'{r.m} {r.n}檔 {P(r.r) if np.isfinite(r.r) else "—"}（股池 {P(r.u)}）' for _, r in q.iterrows()))
import json; print('JS', json.dumps(M.m.tolist())); print('JN', json.dumps([int(v) for v in M.n]))
