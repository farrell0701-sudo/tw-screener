# 觀察 O-166：SP 股賺什麼、適合什麼市場；X1 股池（營收池）或 T_ld 股池下跌時 SP 如何；三者在動能崩盤時的表現（使用者提問）
# 事前寫定：
#   股池（奇數；每月 a＝次月 10 日前最後交易日，a+1 開盤買、下月 a+1 開盤換；等權、未扣成本）：SP＝同 M-497；SP近高＝SP ∩ 離高 ≤5%；X1 股池＝U 內 R4 前 10%（營收池，不是 X1 主候選名單）；T_ld 股池＝U 內 T_ld 前 10%；U＝奇數股池等權；大盤＝加權報酬指數
#   A 賺什麼：①驚喜 × 便宜 四格 ②一年漲幅拆成 營收成長＋市值倍數回升＋其他（股利、股本） ③月內哪幾天賺（1～10 日營收公布期 vs 其他）④對 U、動能、便宜、驚喜、小型 五因子迴歸
#   B 市場：同月（事後）漲跌、漲勢廣／權值帶動、便宜股強弱、動能強弱；事前可知 200 日線、過去 60 日漲幅、20 日波動、便宜價差、近高廣度（各三等分）
#   C 條件下跌：X1 池／T_ld 池 下跌、跌 ≥5%；對照＝SP 下跌、U 下跌（只看「對手下跌」會機械性地讓對手難看，必須雙向看）；月與週；回撤段
#   D 動能崩盤：WML＝12−1 月動能前 10% − 後 10%（奇數 U），各期自己最差 10% 的月份（同 M-488）；分「反彈型」（U 漲）與「急跌型」（U 跌）；另看次月
#   「有差異」＝90%（年區塊）不含 0 且兩期同號。資料：2007～2024-11-24、排除 2013～2014 訊號月；2026-07 的崩盤在 SP 保留集內，不看
#   事前預期：SP 賺「成長被低估＋倍數回升」；最怕權值帶動；三池漲跌同步（相關 >0.8），SP 跌得較少；反彈型崩盤 SP 勝 T_ld 池（便宜股跟著反彈），急跌型也較好
from pathlib import Path
s = Path(__file__).with_name('rev_sp_decompose.py').read_text(encoding='utf-8'); exec(s[:s.index("def res(a, b)")]); rng = np.random.default_rng(166)
px, pt = np.asarray(d.taiex, float), np.asarray(d.taiex_tr, float); ma = pd.Series(px).rolling(200, min_periods=200).mean().to_numpy(); vol = pd.Series(np.log(px)).diff().rolling(20).std().to_numpy() * 252 ** .5; S_, TL = FT['年增驚喜'], f_('tld'); Cf = X.Cf; PN = ['SP', 'SP近高', 'X1池', 'T_ld池']; AL = PN + ['U', '大盤']
rows, DEC, SQ, SEG, seg = [], [], [], [], None; day = np.asarray(dt.day)
for i in allm:
    a, b_ = A2[i], A2.get(i + 1); yr = dt[a].year
    if yr < 2007 or yr in (2013, 2014) or b_ is None or b_ + 1 >= T: seg = None; continue
    ok = X.V[a + 1] & (X.OA[a + 1] > 0) & ~X.LU[a + 1] & ~X.OS[a + 1]; j = np.nonzero(U[a] & odd & np.isfinite(y1[i]))[0]; k = max([q for q in range(len(qi)) if dls[q] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); val, su = rk(rk(LS[i, j]) + gp), rk(S_[i, j]); sp = (val > .67) & (su > .67)
    u = np.nonzero(U[a])[0]; q4 = np.nanquantile(R4[a, u], .9); qt = np.nanquantile(TL[a, u], .9); uo = u[odd[u]]; mo = Cf[a - 21, uo] / Cf[a - 252, uo] - 1; g = np.isfinite(mo); lo, hi = np.quantile(mo[g], [.1, .9]); th = lambda v, m: j[(rk(v) > .67) if m else (rk(v) <= .33)]
    G = {'SP': j[sp], 'SP近高': j[sp & (DH[a, j] >= -.05)], 'X1池': uo[R4[a, uo] >= q4], 'T_ld池': uo[TL[a, uo] >= qt], 'U': uo, 'W': uo[g & (mo >= hi)], 'L': uo[g & (mo <= lo)], 'Vh': j[val > .67], 'Vl': j[val <= .33], 'Sh': j[su > .67], 'Sl': j[su <= .33], 'Bs': th(mv, 0), 'Bb': th(mv, 1)}; G = {c: v[ok[v]] for c, v in G.items()}
    m1 = {c: np.nanmean(op(b_ + 1, v) / op(a + 1, v) - 1) if len(v) >= 3 else np.nan for c, v in G.items()}; near = (DH[a, uo] >= -.05).mean(); vs = np.nanmean(LS[i, G['Vh']]) - np.nanmean(LS[i, G['Vl']])
    rows.append(dict(i=i, a=a, y=yr, 大盤=pt[b_ + 1] / pt[a + 1] - 1, WML=m1['W'] - m1['L'], VAL=m1['Vh'] - m1['Vl'], SUR=m1['Sh'] - m1['Sl'], SMB=m1['Bs'] - m1['Bb'], bull=px[a - 1] > ma[a - 1], p60=px[a - 1] / px[a - 61] - 1, vol=vol[a - 1], vs=vs, near=near, **m1, **{'n' + c: len(G[c]) for c in PN}, ov1=len(set(G['SP']) & set(G['X1池'])) / max(len(G['SP']), 1), ovt=len(set(G['SP']) & set(G['T_ld池'])) / max(len(G['SP']), 1), ov13=len(set(G['X1池']) & set(G['T_ld池'])) / max(len(G['X1池']), 1)))
    if seg is None: seg = dict(N={c: 1. for c in AL}, t=[], v={c: [] for c in AL}); SEG.append(seg)
    for t in range(a + 1, b_ + 1): seg['t'].append(t); [seg['v'][c].append(seg['N'][c] * np.nanmean(Cf[t, G[c]] / op(a + 1, G[c])) if c != '大盤' and len(G[c]) >= 3 else seg['N'][c] * (pt[t] / pt[a] if c == '大盤' else 1.)) for c in AL]
    for c in AL: seg['N'][c] *= (pt[b_] / pt[a]) if c == '大盤' else (1 + m1[c] if np.isfinite(m1[c]) else 1.)
    for h in (50, 250):                                                                      # A① 四格
        if a + 1 + h >= T: continue
        jj = j[ok[j]]; z = op(a + 1 + h, jj) / op(a + 1, jj) - 1; e = z - np.nanmean(z); V_, W_ = val[ok[j]] > .67, su[ok[j]] > .67; SQ.append(dict(h=h, y=yr, t=a, **{n: np.nanmean(e[m]) for n, m in (('便宜＋驚喜', V_ & W_), ('只有便宜', V_ & ~W_), ('只有驚喜', ~V_ & W_), ('都沒有', ~V_ & ~W_))}))
    c12 = A2.get(i + 12)                                                                      # A② 一年漲幅拆解（2012 訊號會跨到合併營收，排除）
    if c12 and c12 + 1 < T and yr != 2012:
        v = uo[ok[uo]]; tr = np.log(op(c12 + 1, v) / op(a + 1, v)); gr = np.clip(np.log(S12[i + 12, v] / S12[i, v]), -2, 2); re = np.clip(LS[i, v] - LS[i + 12, v], -2, 2); f = np.isfinite(tr) & np.isfinite(gr) & np.isfinite(re); D_ = pd.DataFrame(dict(j=v, 漲幅=tr, 營收成長=gr, 倍數回升=re, 其他=tr - gr - re))[f]; m0 = D_.drop(columns='j').mean()
        for c in PN + ['Vh', 'Sh']: q = D_[D_.j.isin(G[c])]; DEC.append(dict(c=c, y=yr, t=a, **(q.drop(columns='j').mean() - m0).to_dict())) if len(q) >= 3 else None
M = pd.DataFrame(rows).set_index('a'); P = lambda v: f'{v * 100:+.1f}'
def bs(v, y): z = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); Z = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([Z[ix].sum(0) for ix in rng.integers(0, len(Z), (4000, len(Z)))]); w = w[:, 0] / w[:, 1]; return z.v.mean(), *np.percentile(w, [5, 95]), z.v[z.y <= 2015].mean(), z.v[z.y > 2015].mean(), len(z)
fm = lambda b: f'{P(b[0])}（{P(b[1])}～{P(b[2])}；{P(b[3])}／{P(b[4])}）'; sig = lambda b: '★' if b[1] * b[2] > 0 and b[3] * b[4] > 0 else ''; E = {c: M[c] - M.U for c in PN}
def two(v, m1_, m0_): ys = np.array(sorted(M.y.unique())); A_ = np.array([[v[m1_ & (M.y == y)].sum(), (m1_ & (M.y == y) & v.notna()).sum(), v[m0_ & (M.y == y)].sum(), (m0_ & (M.y == y) & v.notna()).sum()] for y in ys]); z = np.array([A_[ix].sum(0) for ix in rng.integers(0, len(ys), (4000, len(ys)))]); z = z[(z[:, 1] > 0) & (z[:, 3] > 0)]; w = z[:, 0] / z[:, 1] - z[:, 2] / z[:, 3]; pr = [v[m1_ & k].mean() - v[m0_ & k].mean() for k in (M.y <= 2015, M.y > 2015)]; return v[m1_].mean() - v[m0_].mean(), *np.percentile(w, [5, 95]), *pr
print(f'{len(M)} 個月；每月檔數 ' + '、'.join(f'{c} {M["n" + c].mean():.0f}' for c in PN) + f'；重疊：SP 中屬 X1池 {M.ov1.mean():.0%}、屬 T_ld池 {M.ovt.mean():.0%}；X1池 中屬 T_ld池 {M.ov13.mean():.0%}')
print('月平均報酬／標準差／贏 U：' + '；'.join(f'{c} {P(M[c].mean())}／{M[c].std() * 100:.1f}' + (f'／{fm(bs(E[c], M.y))}' if c in E else '') for c in AL))
print('\nA① 四格（贏股池）'); SQ = pd.DataFrame(SQ)
for h in (50, 250): q = SQ[SQ.h == h]; it = q['便宜＋驚喜'] - q['只有便宜'] - q['只有驚喜'] + q['都沒有']; print(f'  {h} 日：' + '；'.join(f'{n} {fm(bs(q[n], q.y))}' for n in ('便宜＋驚喜', '只有便宜', '只有驚喜', '都沒有')) + f'；相乘效果 {fm(bs(it, q.y))}')
print('\nA② 一年漲幅拆解（log 點，減股池平均）'); DEC = pd.DataFrame(DEC)
for c, n in (('SP', 'SP'), ('SP近高', 'SP近高'), ('Vh', '便宜前 1/3'), ('Sh', '驚喜前 1/3'), ('X1池', 'X1池'), ('T_ld池', 'T_ld池')): q = DEC[DEC.c == c]; print(f'  {n}：' + '｜'.join(f'{k} {fm(bs(q[k], q.y))}' for k in ('漲幅', '營收成長', '倍數回升', '其他')))
DR = pd.concat([pd.DataFrame(g['v'], index=g['t']).pct_change().iloc[1:] for g in SEG]); Y = dt[DR.index].year; dd = day[DR.index]; print('\nA③ 每天贏 U 幾個基點（1 點＝100 基點；括號 90%）')
for c in PN: v = DR[c] - DR.U; print(f'  {c}：' + '、'.join((lambda b: f'{n} {b[0] * 1e4:+.1f}（{b[1] * 1e4:+.1f}～{b[2] * 1e4:+.1f}）')(bs(v[m], Y[m])) for n, m in (('1～10 日', dd <= 10), ('11～20 日', (dd > 10) & (dd <= 20)), ('21 日～月底', dd > 20))))
print('\nA④ 月超額（減 U）對因子迴歸：係數（t）'); F = M[['U', 'WML', 'VAL', 'SUR', 'SMB']]
def ols(y, X_): g = y.notna() & X_.notna().all(axis=1); A_ = np.column_stack([np.ones(g.sum()), X_[g]]); b, *_ = np.linalg.lstsq(A_, y[g], rcond=None); e = y[g] - A_ @ b; se = np.sqrt(np.diag(np.linalg.inv(A_.T @ A_)) * (e @ e) / (len(e) - A_.shape[1])); return b, b / se, 1 - (e @ e) / ((y[g] - y[g].mean()) ** 2).sum()
for c in PN: b, t, r2 = ols(E[c], F); print(f'  {c}：剩餘 {P(b[0])}/月（t {t[0]:.1f}）；' + '、'.join(f'{n} {x:+.2f}（{z:.1f}）' for n, x, z in zip(('U', '動能', '便宜', '驚喜', '小型'), b[1:], t[1:])) + f'；R² {r2:.0%}')
print('\nB 市場狀態：各池贏 U（點／月）'); T3 = lambda c: pd.qcut(M[c], 3, labels=False); up = M['大盤'] > 0; br = M.U >= M['大盤']
def st(title, L): print(f'  〔{title}〕'); [print(f'    {n}（{int(m.sum())} 月）：' + '、'.join(f'{c} {P(E[c][m].mean())}' for c in PN) + f'；絕對 SP {P(M.SP[m].mean())}、X1池 {P(M["X1池"][m].mean())}、T_ld池 {P(M["T_ld池"][m].mean())}、U {P(M.U[m].mean())}、大盤 {P(M["大盤"][m].mean())}') for n, m in L]; print('    首 − 末：' + '、'.join(f'{c} {fm(z)}{sig(z)}' for c in PN for z in [two(E[c], L[0][1], L[-1][1])]))
st('同月 大盤漲跌', [('大盤漲', up), ('大盤跌', ~up)]); st('同月 漲勢廣 vs 權值帶動（只看大盤漲）', [('漲勢廣（U ≥ 大盤）', up & br), ('權值帶動（U < 大盤）', up & ~br)]); st('同月 便宜股強弱', [('便宜股贏', M.VAL > 0), ('便宜股輸', M.VAL <= 0)]); st('同月 動能強弱', [('動能贏', M.WML > 0), ('動能輸', M.WML <= 0)])
st('事前 200 日線', [('線上', M.bull), ('線下', ~M.bull)])
for c, n in (('p60', '事前 大盤過去 60 日漲幅'), ('vol', '事前 大盤 20 日波動'), ('vs', '事前 便宜股與貴股的價差'), ('near', '事前 近高廣度')): q = T3(c); st(n, [('高', q == 2), ('中', q == 1), ('低', q == 0)])
print('\nC 條件下跌（月）：平均報酬；差＝SP − 該池')
def cond(D, y, cs, nm):
    for n, m, o in cs:
        r = f'  {n}（{int(m.sum())} {nm}）：' + '、'.join(f'{c} {P(D[c][m].mean())}' for c in AL) + f'；SP 為正 {(D.SP[m] > 0).mean():.0%}'
        if o: z = bs((D.SP - D[o])[m], y[m]); r += f'；SP − {o} {fm(z)}{sig(z)}、SP 較好 {(D.SP > D[o])[m].mean():.0%}'
        print(r)
C_ = lambda D: [('X1池 跌', D['X1池'] < 0, 'X1池'), ('X1池 跌 ≥5%', D['X1池'] <= -.05, 'X1池'), ('T_ld池 跌', D['T_ld池'] < 0, 'T_ld池'), ('T_ld池 跌 ≥5%', D['T_ld池'] <= -.05, 'T_ld池'), ('反向：SP 跌（比 X1池）', D.SP < 0, 'X1池'), ('反向：SP 跌（比 T_ld池）', D.SP < 0, 'T_ld池'), ('中立：U 跌（比 X1池）', D.U < 0, 'X1池'), ('中立：U 跌（比 T_ld池）', D.U < 0, 'T_ld池'), ('中立：U 跌 ≥5%（比 X1池）', D.U <= -.05, 'X1池'), ('中立：U 跌 ≥5%（比 T_ld池）', D.U <= -.05, 'T_ld池'), ('X1池 輸 U', D['X1池'] < D.U, None), ('T_ld池 輸 U', D['T_ld池'] < D.U, None)]
cond(M, M.y, C_(M), '月'); WK = pd.concat([(lambda z: z.iloc[::5].pct_change().iloc[1:])(pd.DataFrame(g['v'], index=g['t'])) for g in SEG]); print('  —— 週（5 日）——'); cond(WK, pd.Series(dt[WK.index].year, WK.index), C_(WK)[:4] + C_(WK)[6:10], '週')
print('  月相關：' + '、'.join(f'{x}–{y} {M[x].corr(M[y]):.2f}（減 U 後 {(M[x] - M.U).corr(M[y] - M.U):+.2f}）' for x, y in (('SP', 'X1池'), ('SP', 'T_ld池'), ('X1池', 'T_ld池'))) + '；U 跌月捕獲率：' + '、'.join(f'{c} {M[c][M.U < 0].mean() / M.U[M.U < 0].mean():.0%}' for c in PN) + '；U 漲月：' + '、'.join(f'{c} {M[c][M.U > 0].mean() / M.U[M.U > 0].mean():.0%}' for c in PN))
print('\nC② 回撤段（日線、未扣成本）')
for g in SEG:
    V = pd.DataFrame(g['v'], index=g['t']); ddv = V / V.cummax() - 1; n_ = len(V) / 245; print(f'  {dt[V.index[0]].date()}～{dt[V.index[-1]].date()}：' + '、'.join(f'{c} 年化 {P((V[c].iloc[-1]) ** (1 / n_) - 1)}% 最大回撤 {P(ddv[c].min())}%' for c in AL))
    for c in ('X1池', 'T_ld池', 'SP'):
        x, L_ = V[c].copy(), []; w = ddv[c].copy()
        for _ in range(3): e = w.idxmin(); 
        w = ddv[c].copy(); used = np.zeros(len(w), bool); idx = np.asarray(w.index)
        for _ in range(4):
            q = np.where(used, 0, w.to_numpy()); e = int(q.argmin())
            if q[e] > -.12: break
            s0 = int(np.argmax(x.to_numpy()[:e + 1])); r_ = np.nonzero(x.to_numpy()[e:] >= x.to_numpy()[s0])[0]; en = e + (r_[0] if len(r_) else len(x) - 1 - e); used[s0:en + 1] = True; L_.append((s0, e))
        [print(f'    {c} 回撤 {dt[idx[s0]].date()}→{dt[idx[e]].date()}：' + '、'.join(f'{k} {P(V[k].iloc[e] / V[k].iloc[s0] - 1)}' for k in AL)) for s0, e in L_]
print('\nD 動能崩盤月（各期 WML 最差 10%）'); cr = pd.Series(False, M.index)
for k in (M.y <= 2015, M.y > 2015): cr |= k & (M.WML <= M.WML[k].quantile(.10))
rb, fl = cr & (M.U > 0), cr & (M.U <= 0); bt = pd.Series(False, M.index)
for k in (M.y <= 2015, M.y > 2015): bt |= k & (M.WML >= M.WML[k].quantile(.90))
for n, m in (('全部崩盤', cr), ('反彈型（U 漲）', rb), ('急跌型（U 跌）', fl), ('其他月份', ~cr), ('動能最好 10%', bt)): print(f'  {n}（{int(m.sum())} 月；{int((m & (M.y <= 2015)).sum())}／{int((m & (M.y > 2015)).sum())}）：WML {P(M.WML[m].mean())}（贏家 {P(M.W[m].mean())}、輸家 {P(M.L[m].mean())}）｜' + '、'.join(f'{c} {P(M[c][m].mean())}' for c in AL) + '｜贏 U：' + '、'.join(f'{c} {fm(z)}{sig(z)}' for c in PN for z in [bs(E[c][m], M.y[m])]))
for o in ('X1池', 'T_ld池'): z = bs((M.SP - M[o])[cr], M.y[cr]); print(f'  崩盤月 SP − {o} {fm(z)}{sig(z)}、SP 較好 {(M.SP > M[o])[cr].mean():.0%}')
nx = cr.shift(1, fill_value=False) & (M.i.diff() == 1); print(f'  崩盤後次月（{int(nx.sum())} 月）：' + '、'.join(f'{c} {P(M[c][nx].mean())}' for c in AL)); print('  逐月：'); [print(f'    {mi[int(r.i) + 1]}：WML {P(r.WML)}（贏 {P(r.W)}、輸 {P(r.L)}）｜' + '、'.join(f'{c} {P(r[c])}' for c in AL)) for _, r in M[cr].iterrows()]
M.to_pickle('/tmp/o166_M.pkl')
