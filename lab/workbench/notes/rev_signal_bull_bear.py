# 觀察 O-162：營收類訊號在多頭、空頭觸發的差異（使用者提問）
# 事前寫定：
#   狀態①觸發時：訊號日前一日 加權指數收盤 > 200 日均線＝多頭（避免前視）；對照＝使用者多空點（L155.bull_line，同樣用前一日）
#   狀態②持有期：同期加權報酬指數 60／250 日 漲或跌（事後，只看防禦力）
#   訊號：驚喜、創高、營收÷市值、營收＋毛利÷市值（高 1/5）；要避開＝年增高但驚喜低、連續在營收池 7～12 次。報酬減同日奇數股池；另報高組絕對報酬與 ≤−20%（60 日）、≤−30%（250 日）
#   「有差異」＝多頭 − 空頭 的 95%（年區塊）不含 0
#   各段空頭：200 日線下連續 ≥2 個月為一段，逐月換股（每月重排、a+1 開盤 → 下月 a+1 開盤）累計
#   資料：奇數、2007～2024-11-24、排除 2013～2014
from pathlib import Path
s = Path(__file__).with_name('rev_sp_decompose.py').read_text(encoding='utf-8'); exec(s[:s.index("def res(a, b)")]); import L155
px, pt = np.asarray(d.taiex, float), np.asarray(d.taiex_tr, float); ma = pd.Series(px).rolling(200, min_periods=200).mean().to_numpy(); BL = px > ma
B2 = ~np.asarray(L155.bull_line(px, dt), bool)                                  # bull_line 回傳的是「空頭」布林
S_ = FT['年增驚喜']; stk = np.zeros(len(keys), int); rows, mon, prev = [], [], None
for i in allm:
    a = A2[i]; yr = dt[a].year; q = np.nonzero(U[a] & np.isfinite(R4[a]))[0]
    if len(q): P = np.zeros(len(stk), bool); P[q[R4[a, q] >= np.quantile(R4[a, q], .9)]] = True; stk = np.where(P, stk + 1, 0)
    if yr < 2007 or yr in (2013, 2014) or a + 61 >= T: continue
    j = np.nonzero(U[a] & odd & X.V[a + 1] & (X.OA[a + 1] > 0) & np.isfinite(y1[i]))[0]; k = max([q_ for q_ in range(len(qi)) if dls[q_] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); sp = rk(LS[i, j]); ry, rs = rk(y1[i, j]), rk(S_[i, j])
    G_ = {'驚喜': rs > .8, '創高': rk(FT['營收創高'][i, j]) > .8, '營收÷市值': sp > .8, '營收＋毛利÷市值': rk(sp + gp) > .8, '便宜＋驚喜': (rk(sp + gp) > .67) & (rs > .67), '避開：高成長放慢': (ry > .67) & (rs <= .33), '避開：連續 7～12 次': (stk[j] >= 7) & (stk[j] <= 12), '股池': np.ones(len(j), bool)}; base = dict(y=yr, a=a, bull=bool(BL[a - 1]), bull2=bool(B2[a - 1]) if B2 is not None else np.nan)
    for h in (60, 250):
        if a + 1 + h >= T: continue
        z = op(a + 1 + h, j) / op(a + 1, j) - 1; e = z - np.nanmean(z); mk = pt[a + 1 + h] / pt[a + 1] - 1
        for c, m_ in G_.items():
            if m_.sum() >= (3 if '避開' in c else 5): rows.append(base | dict(c=c, h=h, e=np.nanmean(e[m_]), r=np.nanmean(z[m_]), lt=np.nanmean(z[m_] <= (-.2 if h == 60 else -.3)), up=mk > 0, mk=mk, n=m_.sum()))
    b_ = A2.get(i + 1)
    if b_ and b_ + 1 < T: z = op(b_ + 1, j) / op(a + 1, j) - 1; mon.append(base | dict(i=i, mk=pt[b_ + 1] / pt[a + 1] - 1, **{c: np.nanmean(z[m_]) if m_.sum() >= 3 else np.nan for c, m_ in G_.items()}))
R_, M = pd.DataFrame(rows), pd.DataFrame(mon)
def two(q, s1, c='e'):
    a_, b_ = q[q[s1] == True], q[q[s1] == False]; ys = np.array(sorted(q.y.unique())); A_ = np.array([[*(lambda v: (v.sum(), len(v)))(a_[a_.y == y][c].dropna()), *(lambda v: (v.sum(), len(v)))(b_[b_.y == y][c].dropna())] for y in ys]); z = np.array([A_[ix].sum(0) for ix in rg.integers(0, len(ys), (4000, len(ys)))]); z = z[(z[:, 1] > 0) & (z[:, 3] > 0)]; u, v = z[:, 0] / z[:, 1], z[:, 2] / z[:, 3]; pc = lambda w: np.percentile(w, [2.5, 97.5]) if len(w) else np.array([np.nan, np.nan]); return a_[c].mean(), pc(u), b_[c].mean(), pc(v), a_[c].mean() - b_[c].mean(), pc(u - v), len(a_), len(b_)
f1 = lambda m, c: f'{m * 100:+.1f}（{c[0] * 100:+.1f}～{c[1] * 100:+.1f}）'
print(f'{M.shape[0]} 個月；200 日線上 {M.bull.mean():.0%}、多空點上 {M.bull2.mean():.0%}')
for h in (60, 250):
    for st, l in (('bull', '①觸發時 200 日線 上／下'), ('bull2', '①對照 多空點 上／下'), ('up', '②持有期大盤 漲／跌')):
        if st == 'bull2' and B2 is None: continue
        print(f'\n{h} 日｜{l}')
        for c in G_:
            q = R_[(R_.h == h) & (R_.c == c)]; t = two(q, st); r1_, r0_ = q[q[st] == True], q[q[st] == False]; print(f'  {c}：' + (f'贏股池 {f1(t[0], t[1])} vs {f1(t[2], t[3])}｜差 {f1(t[4], t[5])}{" ←有差異" if t[5][0] * t[5][1] > 0 else ""}｜' if c != '股池' else '') + f'絕對 {r1_.r.mean() * 100:+.1f} vs {r0_.r.mean() * 100:+.1f}%｜大跌 {r1_["lt"].mean():.0%} vs {r0_["lt"].mean():.0%}｜{t[6]}、{t[7]} 月')
print('\n各段空頭（200 日線下連續 ≥2 月；逐月換股累計 %）'); seg = ((M.bull != M.bull.shift()) | (M.i.diff() != 1)).cumsum(); cs = ['mk', '股池', '驚喜', '創高', '營收÷市值', '營收＋毛利÷市值', '便宜＋驚喜']; print('  期間｜' + '｜'.join(['大盤'] + cs[1:]))
for _, g in M[~M.bull].groupby(seg):
    if len(g) >= 2: print(f'  {mi[g.i.iloc[0] + 1]}～{mi[g.i.iloc[-1] + 1]}（{len(g)} 月）｜' + '｜'.join(f'{((1 + g[c].fillna(0)).prod() - 1) * 100:+.0f}' for c in cs))
dn = M[M.mk < 0]; up = M[M.mk > 0]; print(f'\n大盤下跌的月份（{len(dn)}）贏股池：', '、'.join(f'{c} {(dn[c] - dn.股池).mean() * 100:+.2f}' for c in cs[2:]), f'｜上漲月份（{len(up)}）：', '、'.join(f'{c} {(up[c] - up.股池).mean() * 100:+.2f}' for c in cs[2:])); w = M[M.mk <= M.mk.quantile(.1)]; print(f'  大盤最差 10% 月份（{len(w)}，平均 {w.mk.mean() * 100:+.1f}%）股池 {w.股池.mean() * 100:+.1f}%；贏股池', '、'.join(f'{c} {(w[c] - w.股池).mean() * 100:+.2f}' for c in cs[2:]))
