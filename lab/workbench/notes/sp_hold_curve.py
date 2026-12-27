# 觀察 O-167：SP 股的持有報酬曲線與日超額效率（使用者提出）
# 事前寫定：
#   名單同 O-166（奇數；SP、SP近高、X1池、T_ld池）；a+1 開盤買、持有第 h 天收盤（h＝1～250）；買進後不調整；減同日奇數股池 U（同樣買進不動）
#   同一批訊號看到底：訊號須有滿 250 日報酬（2024-11-24 以前），避免各天數樣本不同；另用全部訊號核對前 60 日
#   ①持有曲線＝累計贏 U；90%（年區塊）②日超額＝籃子當日報酬 − U 籃子當日報酬，分段平均（基點／天）③效率＝累計超額 ÷ 天數；扣一次來回成本 1.07% 後的效率，最高點＝「單看超額最划算的抱法」
#   ④拆開：新入選（上月不在）、下月續留、下月掉出（從下月換股日起算）——掉出後還有沒有超額，決定該不該提早賣
#   「還有效」＝該段日超額 90% 不含 0 且兩期同號。資料：2007～2024-11-24、排除 2013～2014 訊號月
#   事前預期：前 20 日最快、之後遞減，約 60～120 日還有；扣成本後最佳約 40～80 日；掉出後超額減半
from pathlib import Path
s0 = Path(__file__).with_name('sp_what_it_earns.py').read_text(encoding='utf-8'); s0 = s0[:s0.index("rows, DEC, SQ")]; exec(s0); import json
rng = np.random.default_rng(167); H = 250; Cx = X.Cf; L = {}
for i in allm:                                                                               # 每月名單
    a = A2[i]; yr = dt[a].year
    if yr < 2007 or yr in (2013, 2014) or a + 2 >= T: continue
    ok = X.V[a + 1] & (X.OA[a + 1] > 0) & ~X.LU[a + 1] & ~X.OS[a + 1]; j = np.nonzero(U[a] & odd & np.isfinite(y1[i]))[0]; k = max([q for q in range(len(qi)) if dls[q] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); sp = (rk(rk(LS[i, j]) + gp) > .67) & (rk(S_[i, j]) > .67)
    u = np.nonzero(U[a])[0]; uo = u[odd[u]]; G = {'SP': j[sp], 'SP近高': j[sp & (DH[a, j] >= -.05)], 'X1池': uo[R4[a, uo] >= np.nanquantile(R4[a, u], .9)], 'T_ld池': uo[TL[a, uo] >= np.nanquantile(TL[a, u], .9)], 'U': uo}; L[i] = {c: (v, v[ok[v]]) for c, v in G.items()}
def path(a, s, h=H): m = min(h, T - 2 - a); z = np.full(h + 1, np.nan); z[0] = 1; z[1:m + 1] = np.nanmean(Cx[a + 1:a + 1 + m][:, s] / op(a + 1, s), axis=1) if len(s) >= 3 else np.nan; return z
def bs(M_, y): y = np.asarray(y); ys = np.unique(y); S = np.array([np.nansum(M_[y == q], 0) for q in ys]); N = np.array([np.isfinite(M_[y == q]).sum(0) for q in ys]); ix = rng.integers(0, len(ys), (3000, len(ys))); w = S[ix].sum(1) / N[ix].sum(1); return np.nanmean(M_, 0), *np.nanpercentile(w, [5, 95], axis=0), np.nanmean(M_[y <= 2015], 0), np.nanmean(M_[y > 2015], 0)
PN = ['SP', 'SP近高', 'X1池', 'T_ld池']; full = [i for i in L if A2[i] + H + 2 < T]; print(f'滿 250 日的訊號月 {len(full)}（{dt[A2[full[0]]].date()}～{dt[A2[full[-1]]].date()}）；全部 {len(L)}')
BK = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 60), (61, 90), (91, 120), (121, 180), (181, 250)]; P = lambda v: f'{v * 100:+.1f}'; bp = lambda v: f'{v * 1e4:+.1f}'; js = {}
pu = {i: path(A2[i], L[i]['U'][1]) for i in L}; RT_ = lambda z: z[1:] / z[:-1] - 1
def show(nm, ent, keep):                                                                       # ent＝[(i, 起始a, 股票, U 路徑)]
    Z = np.array([path(a, s) for _, a, s, _ in ent]); W = np.array([w for *_, w in ent]); y = np.array([dt[a].year for _, a, _, _ in ent]); E = Z - W; d1 = np.array([RT_(z) - RT_(w) for z, w in zip(Z, W)]); c = bs(E, y); g = np.isfinite(E[:, 60]); print(f'\n■ {nm}（{int(g.sum())} 月、每月 {np.mean([len(s) for _, _, s, _ in ent if len(s) >= 3]):.0f} 檔）')
    print('  持有曲線 贏 U：' + '、'.join(f'{h}日 {P(c[0][h])}（{P(c[1][h])}～{P(c[2][h])}；{P(c[3][h])}／{P(c[4][h])}）' for h in (5, 10, 20, 40, 60, 90, 120, 180, 250)) + f'；絕對 20／60／120／250 日 ' + '／'.join(P(np.nanmean(Z[:, h]) - 1) for h in (20, 60, 120, 250)))
    r = []; print('  日超額（基點／天）：', end='')
    for p, q in BK: b = bs(np.nanmean(d1[:, p - 1:q], 1)[:, None], y); b = [float(np.ravel(v)[0]) for v in b]; r.append(b[0] * 1e4); print(f'{p}～{q}日 {bp(b[0])}（{bp(b[1])}～{bp(b[2])}；{bp(b[3])}／{bp(b[4])}）{"★" if b[1] > 0 and min(b[3:]) > 0 else ""}', end='、')
    hs = np.arange(1, H + 1); ef = c[0][1:] / hs * 1e4; net = (c[0][1:] - .0107) / hs * 1e4; hb = int(np.nanargmax(net)) + 1; ok_ = hs[net >= .9 * np.nanmax(net)]; hv = [int(np.nanargmax((c[k][1:] - .0107) / hs)) + 1 for k in (3, 4)]; print(f'\n  扣成本效率最高：抱 {hb} 日（{net[hb - 1]:.1f} 基點／天；≥9 成的範圍 {ok_.min()}～{ok_.max()} 日；兩期各自 {hv[0]}／{hv[1]} 日）；' + '、'.join(f'{h}日 毛 {ef[h - 1]:.1f} 淨 {net[h - 1]:.1f}' for h in (5, 10, 20, 30, 40, 50, 60, 90, 120, 180, 250)))
    if keep: js[nm] = dict(cum=[round(float(x) * 100, 2) for x in c[0]], lo=[round(float(x) * 100, 2) for x in c[1]], hi=[round(float(x) * 100, 2) for x in c[2]], bk=[round(x, 1) for x in r], net=[round(float(x), 1) for x in net], day=[round(float(x) * 1e4, 1) for x in np.nanmean(d1, 0)], abs=[round(float(x - 1) * 100, 2) for x in np.nanmean(Z, 0)])
    return E, y
for c in PN: show(c, [(i, A2[i], L[i][c][1], pu[i]) for i in full], True)
print('\n── 核對：全部訊號（含不滿 250 日）前 60 日 贏 U：' + '、'.join(f'{c} {P(np.nanmean([path(A2[i], L[i][c][1])[60] - pu[i][60] for i in L]))}' for c in PN))
print('\n── SP 拆開 ──')
pr = lambda i, c: set(L[i - 1][c][0].tolist()) if i - 1 in L else None
for c in ('SP', 'SP近高'):
    show(f'{c} 新入選（上月不在）', [(i, A2[i], np.array([v for v in L[i][c][1] if v not in pr(i, c)], int), pu[i]) for i in full if pr(i, c) is not None], c == 'SP')
    st, dr = [], []                                                                            # 下月換股日起算：上月在名單、這月仍在／掉出（這月 U 內可交易）
    for i in full:
        q = pr(i, c)
        if q is None: continue
        now, tr_ = set(L[i][c][0].tolist()), set(L[i]['U'][1].tolist()); st.append((i, A2[i], np.array([v for v in q if v in now and v in tr_], int), pu[i])); dr.append((i, A2[i], np.array([v for v in q if v not in now and v in tr_], int), pu[i]))
    show(f'{c} 續留（從這月換股日起算）', st, c == 'SP'); show(f'{c} 掉出（從這月換股日起算）', dr, c == 'SP')
why = []                                                                                       # SP 掉出原因
for i in full:
    if i - 1 not in L: continue
    a = A2[i]; j = np.nonzero(U[a] & odd & np.isfinite(y1[i]))[0]; k = max([q for q in range(len(qi)) if dls[q] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); val = pd.Series(rk(rk(LS[i, j]) + gp), j); su = pd.Series(rk(S_[i, j]), j); now = set(L[i]['SP'][0].tolist()); tr_ = set(L[i]['U'][1].tolist())
    for v in L[i - 1]['SP'][0]:
        if v in now or v not in tr_ or v not in val.index: continue
        cv, cs = not val[v] > .67, not su[v] > .67; why.append((i, v, '驚喜不在' if cs and not cv else ('不便宜了' if cv and not cs else '兩者都不在')))
W_ = pd.DataFrame(why, columns=['i', 'j', 'w']); print('\n── SP 掉出原因：' + '、'.join(f'{k} {v:.0%}' for k, v in W_.w.value_counts(normalize=True).items()))
for k in ('驚喜不在', '不便宜了'): show(f'SP 掉出：{k}', [(i, A2[i], g.j.to_numpy(), pu[i]) for i, g in W_[W_.w == k].groupby('i')], False)
json.dump(js, open('/tmp/o167.json', 'w'), ensure_ascii=False)
