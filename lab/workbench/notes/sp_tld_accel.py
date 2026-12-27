# 觀察 O-163：SP 股（驚喜＋便宜）裡，T_ld 60 日加速度超過門檻才買，50 日／一年 vs 隨機一天買（使用者提出）
# 事前寫定：
#   SP 股＝每月次月 10 日前最後交易日 a：年增驚喜、營收＋毛利÷市值（已公布財報）都在奇數股池前 1/3；有效 a～下月 a 前一日。T_ld＝工作台預設
#   加速度 A＝T_ld(t) − T_ld(t−60)；驚喜式 Z＝(T_ld − 前 60 日平均) ÷ 前 60 日標準差。門檻＝SP 股票日分布的 50／67／80／90／95 百分位（列出數值）
#   事件＝在 SP 期間內由 ≤門檻 變 >門檻（入池當天已超過者算入池日觸發，另分開報），同檔 50 日冷卻；t+1 開盤買、持有 50／250 日
#   對照：R1 SP 股票日全體平均（＝隨機一天的期望值）、R3 同日其他 SP 股平均、入池隔日就買；另對非 SP 股做同樣事件
#   「有良效」＝事件 − 同日 SP 在 50 與 250 日都 >0、95%（年區塊）不含 0、兩期同號，且相鄰門檻同號。報酬減同日奇數股池
#   資料：奇數、2007～2024-11-24、排除 2013～2014
from pathlib import Path
s = Path(__file__).with_name('rev_sp_decompose.py').read_text(encoding='utf-8'); exec(s[:s.index("def res(a, b)")]); S_ = FT['年增驚喜']; TL = f_('tld'); N = len(keys); OAf = np.where(X.OA > 0, X.OA, Cf).astype(np.float32); A_ = np.full_like(TL, np.nan); A_[60:] = TL[60:] - TL[:-60]; q_ = pd.DataFrame(TL); Z_ = ((q_ - q_.rolling(60, min_periods=40).mean().shift(1)) / q_.rolling(60, min_periods=40).std().shift(1)).to_numpy()
FW = {}
for h in (50, 250): z = np.full_like(OAf, np.nan); z[:-(h + 1)] = OAf[h + 1:] / np.where(OAf[1:-h] > 0, OAf[1:-h], np.nan) - 1; z[max(T - h - 1, 0):] = np.nan; FW[h] = z
SP = np.zeros((T, N), bool); IN = np.zeros((T, N), bool); prev = np.zeros(N, bool); cnt = []
for i in allm:
    a, b_ = A2[i], min(A2.get(i + 1, T), T); yr = dt[a].year
    if yr < 2007 or yr in (2013, 2014) or a + 1 >= T: prev[:] = False; continue
    j = np.nonzero(U[a] & odd & np.isfinite(y1[i]))[0]; k = max([x for x in range(len(qi)) if dls[x] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan); m_ = (rk(rk(LS[i, j]) + gp) > .67) & (rk(S_[i, j]) > .67); sp = np.zeros(N, bool); sp[j[m_]] = True; SP[a:b_, sp] = True; IN[a, sp & ~prev] = True; prev = sp; cnt.append(sp.sum())
BUY = np.zeros((T, N), bool); BUY[:T - 1] = X.V[1:T] & (X.OA[1:T] > 0) & ~X.LU[1:T] & ~X.OS[1:T]; Uo = U[:T] & odd & BUY; yrs = np.array([dt[t].year for t in range(T)]); act = SP.any(1); E, Es = {}, {}
for h in (50, 250):
    v = FW[h][:T]; u = np.where(Uo, v, np.nan); m0 = np.nanmean(u, 1, keepdims=True); E[h] = v - m0; w = np.where(SP & BUY, E[h], np.nan); nn = np.isfinite(w).sum(1, keepdims=True); tot = np.nansum(w, 1, keepdims=True); Es[h] = E[h] - (tot - np.nan_to_num(w)) / np.maximum(nn - 1, 1); Es[h][:, :] = np.where(nn >= 5, Es[h], np.nan)
print(f'SP 股每月 {np.mean(cnt):.0f} 檔；SP 股票日 {(SP & BUY).sum()}'); rg = np.random.default_rng(163)
def bs(v, y): d_ = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); M = d_.groupby('y').v.agg(['sum', 'size']).to_numpy(); z = np.array([M[ix].sum(0) for ix in rg.integers(0, len(M), (3000, len(M)))]); z = z[:, 0] / z[:, 1]; return d_.v.mean(), *np.percentile(z, [2.5, 97.5]), d_.v[d_.y <= 2015].mean(), d_.v[d_.y > 2015].mean()
fm = lambda b, k=100, p=1: f'{b[0] * k:+.{p}f}（{b[1] * k:+.{p}f}～{b[2] * k:+.{p}f}；{b[3] * k:+.{p}f}／{b[4] * k:+.{p}f}）'
ii, jj = np.nonzero(SP & BUY); base = {h: (FW[h][ii, jj], E[h][ii, jj]) for h in (50, 250)}
print('\n一、隨機一天（SP 股票日全體）：' + '；'.join(f'{h} 日 平均 {np.nanmean(base[h][0]) * 100:+.1f}%、中位 {np.nanmedian(base[h][0]) * 100:+.1f}%、贏股池 {fm(bs(base[h][1], yrs[ii]))}' for h in (50, 250)))
for nm, V in (('加速度 A', A_), ('驚喜式 Z', Z_), ('T_ld 水準', TL)):
    v = V[ii, jj]; ok = np.isfinite(v); g = np.ceil(pd.Series(v[ok]).rank(pct=True) * 10).to_numpy(); print(f'\n二、{nm} 十等份（SP 股票日；1＝最低）：'); [print(f'  {h} 日贏股池：' + ' '.join(f'{np.nanmean(base[h][1][ok][g == k]) * 100:+.1f}' for k in range(1, 11)) + '｜減同日 SP：' + ' '.join(f'{np.nanmean(Es[h][ii, jj][ok][g == k]) * 100:+.1f}' for k in range(1, 11))) for h in (50, 250)]; print('  切點', ' '.join(f'{x:.1f}' for x in np.nanpercentile(v, np.arange(10, 100, 10))))
def events(V, th, M):
    c = M & np.isfinite(V[:T]) & (V[:T] > th); pv = np.zeros_like(c); pv[1:] = V[:T - 1] > th; new = np.zeros_like(c); new[1:] = M[1:] & ~M[:-1]; cr = c & (~pv | new); al = c & pv & new; tt, kk = np.nonzero(cr & BUY); last = np.full(N, -999); keep = np.zeros(len(tt), bool)
    for z, (t, k) in enumerate(zip(tt, kk)):
        if t - last[k] > 50: keep[z] = True; last[k] = t
    return tt[keep], kk[keep], al[tt[keep], kk[keep]]
NS = np.zeros((T, N), bool); NS[act] = (Uo & ~SP)[act]; EV = {}
for nm, V in (('加速度 A', A_), ('驚喜式 Z', Z_)):
    print(f'\n三、{nm} 超過門檻才買')
    for p_ in (50, 67, 80, 90, 95):
        th = np.nanpercentile(V[ii, jj], p_); t, k, al = events(V, th, SP); EV[nm, p_] = (t, k, al); y = yrs[t]; o = [f'  門檻 {p_} 百分位（{th:.1f}）：{len(t)} 筆、每年 {len(t) / 16:.0f}、入池當天已超過 {al.mean():.0%}']
        for h in (50, 250): r = FW[h][t, k]; o.append(f'{h} 日 平均 {np.nanmean(r) * 100:+.1f}%、贏股池 {fm(bs(E[h][t, k], y))}、減同日 SP {fm(bs(Es[h][t, k], y))}'); o.append(f'大跌 {np.nanmean(r[np.isfinite(r)] <= (-.2 if h == 50 else -.3)):.0%}（隨機 {np.mean(base[h][0][np.isfinite(base[h][0])] <= (-.2 if h == 50 else -.3)):.0%}）、大漲 {np.nanmean(r[np.isfinite(r)] >= (.3 if h == 50 else 1.)):.0%}（{np.mean(base[h][0][np.isfinite(base[h][0])] >= (.3 if h == 50 else 1.)):.0%}）')
        t2, k2, a2 = events(V, th, NS); o.append(f'非 SP 同事件 {len(t2)} 筆 贏股池 50 日 {np.nanmean(E[50][t2, k2]) * 100:+.1f}、250 日 {np.nanmean(E[250][t2, k2]) * 100:+.1f}'); o.append(f'只算途中觸發（{(~al).sum()}）減同日 SP 50 日 {np.nanmean(Es[50][t, k][~al]) * 100:+.1f}、250 日 {np.nanmean(Es[250][t, k][~al]) * 100:+.1f}'); print('｜'.join(o))
print('\n四、等訊號 vs 一入選就買（加速度 A，以每次入選為單位；最多等到離開 SP）'); st, sk = np.nonzero(IN & BUY)
end = np.array([t + (np.argmin(SP[t:, k]) if not SP[t:, k].all() else T - t) for t, k in zip(st, sk)]); ys = yrs[st]; print(f'  入選 {len(st)} 次、在池中位 {np.median(end - st):.0f} 日；入選隔日就買：' + '、'.join(f'{h} 日贏股池 {fm(bs(E[h][st, sk], ys))}' for h in (50, 250)))
for p_ in (50, 67, 80, 90):
    th = np.nanpercentile(A_[ii, jj], p_); hit = np.array([next((x for x in range(t, e) if A_[x, k] > th and BUY[x, k]), -1) for t, e, k in zip(st, end, sk)]); g = hit >= 0; late = g & (hit > st); print(f'  門檻 {p_}：會觸發 {g.mean():.0%}（途中才觸發 {late.mean():.0%}、中位等 {np.median((hit - st)[late]) if late.any() else 0:.0f} 日）｜觸發者：入選日買 50／250 日 {np.nanmean(E[50][st, sk][g]) * 100:+.1f}／{np.nanmean(E[250][st, sk][g]) * 100:+.1f} → 觸發日買 {np.nanmean(E[50][hit[g], sk[g]]) * 100:+.1f}／{np.nanmean(E[250][hit[g], sk[g]]) * 100:+.1f}｜從未觸發者 {np.nanmean(E[50][st, sk][~g]) * 100:+.1f}／{np.nanmean(E[250][st, sk][~g]) * 100:+.1f}')
print('\n五、T_ld 水準 × 加速度（SP 股票日三等份；贏股池，列＝水準低→高、欄＝加速度低→高）'); v1, v2 = TL[ii, jj], A_[ii, jj]; g1, g2 = np.ceil(pd.Series(v1).rank(pct=True) * 3).to_numpy(), np.ceil(pd.Series(v2).rank(pct=True) * 3).to_numpy()
for h in (50, 250): print(f'  {h} 日：', ' ｜ '.join(' '.join(f'{np.nanmean(base[h][1][(g1 == a) & (g2 == b)]) * 100:+.1f}' for b in (1, 2, 3)) for a in (1, 2, 3)))

# 六、看完結果後補查（觀察）：趨勢「水準」當濾網——每月選股日 a 就分，隔日買；和同日其他 SP 股比
print('\n六、T_ld 水準當濾網（每月選股日分組、隔日開盤買；減同日 SP 平均，按月等權）'); mt, mk_ = [], []
for i in allm:
    a = A2[i]
    if a + 1 < T and SP[a].any(): k = np.nonzero(SP[a] & BUY[a])[0]; mt += [a] * len(k); mk_ += list(k)
mt, mk_ = np.array(mt), np.array(mk_); Q = pd.DataFrame(dict(t=mt, k=mk_, y=yrs[mt], L=TL[mt, mk_], A=A_[mt, mk_], dh=DH[mt, mk_], e50=E[50][mt, mk_], e250=E[250][mt, mk_], r50=FW[50][mt, mk_], r250=FW[250][mt, mk_])); Q['lr'] = Q.groupby('t').L.rank(pct=True); Q['ar'] = Q.groupby('t').A.rank(pct=True); xs = {t: set(np.asarray(X.lists(X.rd[int(np.searchsorted(np.asarray(X.rd), t))])).tolist()) for t in Q.t.unique() if np.searchsorted(np.asarray(X.rd), t) < len(X.rd)}; Q['x1'] = [k in xs.get(t, ()) for t, k in zip(Q.t, Q.k)]
tq = {t: np.nanquantile(TL[t][Uo[t]], .9) for t in Q.t.unique()}; Q['pool'] = Q.L >= Q.t.map(tq); bl = pd.Series(np.asarray(d.taiex, float)); bl = (bl > bl.rolling(200).mean()).to_numpy(); Q['bull'] = bl[Q.t - 1]
F6 = {'趨勢最強 1/3': Q.lr > 2 / 3, '趨勢最弱 1/3': Q.lr <= 1 / 3, 'T_ld > 0': Q.L > 0, 'T_ld ≤ 0': Q.L <= 0, '加速度最高 1/3': Q.ar > 2 / 3, '離高 ≤5%': Q.dh >= -.05, '離高 >20%': Q.dh < -.2, 'T_ld 股池（前 10%）': Q.pool, '在 X1 名單': Q.x1}
def g6(m, c): u = Q[m].groupby('t')[c].mean(); v = (u - Q.groupby('t')[c].mean()).dropna(); return fm(bs(u.dropna(), yrs[u.dropna().index])), fm(bs(v, yrs[v.index]))
for n_, m in F6.items(): z = [g6(m, c) for c in ('e50', 'e250')]; q = Q[m]; print(f'  {n_}（{m.mean():.0%}、每月 {m.sum() / Q.t.nunique():.0f} 檔）：50 日贏股池 {z[0][0]}、減全部 SP {z[0][1]}｜250 日 {z[1][0]}、減全部 SP {z[1][1]}｜50 日大跌 {(q.r50 <= -.2).mean():.0%}、250 日大跌 {(q.r250 <= -.3).sum() / q.r250.notna().sum():.0%}')
for st in (True, False): q = Q[Q.bull == st]; print(f'  200 日線{"上" if st else "下"}：最強 1/3 − 最弱 1/3 50 日', fm(bs((v := (q[q.lr > 2 / 3].groupby("t").e50.mean() - q[q.lr <= 1 / 3].groupby("t").e50.mean()).dropna()), yrs[v.index])), '｜250 日', fm(bs((v := (q[q.lr > 2 / 3].groupby("t").e250.mean() - q[q.lr <= 1 / 3].groupby("t").e250.mean()).dropna()), yrs[v.index])))
v = (Q[Q.lr > 2 / 3].groupby('t')[['e50', 'e250']].mean() - Q[Q.lr <= 1 / 3].groupby('t')[['e50', 'e250']].mean()); print('  最強 − 最弱：50 日', fm(bs(v.e50, yrs[v.index])), '｜250 日', fm(bs(v.e250, yrs[v.index]))); jj2, tt2 = [], []
for i in allm:                                                                                    # 對照：同樣濾網用在全股池
    a = A2[i]
    if a in set(Q.t.unique()): k = np.nonzero(Uo[a])[0]; r = rk(TL[a, k]); jj2.append([yrs[a], np.nanmean(E[50][a, k][r > 2 / 3]) - np.nanmean(E[50][a, k][r <= 1 / 3]), np.nanmean(E[250][a, k][r > 2 / 3]) - np.nanmean(E[250][a, k][r <= 1 / 3])])
jj2 = np.array(jj2); print('  全股池同樣比較：50 日', fm(bs(jj2[:, 1], jj2[:, 0])), '｜250 日', fm(bs(jj2[:, 2], jj2[:, 0])))
