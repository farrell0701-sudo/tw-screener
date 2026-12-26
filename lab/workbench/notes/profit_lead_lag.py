# 觀察 O-157：獲利成長相對股價是領先、同時還是滯後資訊（使用者提問）
# 事前寫定（描述）：單季獲利年增 G＝(NI_q − NI_{q−4}) ÷ 平均(|NI_q|,|NI_{q−4}|)，範圍 −2～2，只用排名
#   股價窗：第 q 季往前 4 季、當季、季底→法定公布日、公布隔日開盤→20／60 日；每窗算同時點橫斷面排名相關（IC），年區塊 95%
#   「股價領先」＝當季以前各季 IC > 0 且不含 0；「公布後還有用」＝公布後 60 日 IC 的 95% 不含 0、兩期同號
#   對照：營收單季年增（月營收次月 10 日就知道）與 G 的同季相關；公布後 IC 扣掉前面股價已反映者（對前 2 季報酬取殘差）
#   X1 接續 O-156：訊號前一年股價 vs 訊號後一年獲利成長
#   資料：奇數、季底 2005-03～2024-06、所有報酬在 2024-11-24 以前；股池＝當季開始時的 U
from pathlib import Path
s = Path(__file__).with_name('rev_realized_profit.py').read_text(encoding='utf-8'); exec(s[:s.index("ttm = lambda c")].rstrip().rstrip(';').replace('__file__', repr(str(Path(__file__).resolve()))).replace("'OperatingIncome'])]", "'OperatingIncome', 'Revenue'])]"))
Qn = lambda c: W[c].unstack(0).reindex(index=qi, columns=keys).to_numpy(float); NI, RV = Qn('ni'), Qn('Revenue'); G = np.full_like(NI, np.nan); G[4:] = (NI[4:] - NI[:-4]) / ((np.abs(NI[4:]) + np.abs(NI[:-4])) / 2); RG = np.full_like(RV, np.nan); RG[4:] = np.where(RV[:-4] > 0, RV[4:] / np.where(RV[:-4] > 0, RV[:-4], 1) - 1, np.nan)
Cf = np.asarray(X.Cf, float); op = lambda i, s: np.where(X.OA[i, s] > 0, X.OA[i, s], Cf[i, s]); en = [int(dt.searchsorted(q, side='right')) - 1 for q in qi]
def dl(q): y, m = q.year, q.month; r = {3: (y, 5, 15), 6: (y, 8, 14) if y >= 2013 else (y, 9, 14), 9: (y, 11, 14), 12: (y + 1, 3, 31) if y >= 2011 else (y + 1, 4, 30)}[m]; return pd.Timestamp(*r)
rk = lambda v: pd.Series(v).rank(pct=True).to_numpy(); rg = np.random.default_rng(157); rows, dec = [], []
for i in range(8, len(qi)):
    a = int(dt.searchsorted(dl(qi[i]), side='right')) - 1
    if qi[i] < pd.Timestamp('2005-03-01') or a + 1 >= T: continue
    m = np.nonzero(U[en[i - 1]] & odd & np.isfinite(G[i]) & np.isfinite(RG[i]))[0]; o = dict(y=qi[i].year, n=len(m)); g = rk(G[i, m]); w = {}
    if len(m) < 100: continue                                                                   # 2005～2006 財報幾乎空白（年增 2007 起才有），排除
    for k in range(-4, 1):
        if en[i + k - 1] > 250: w[f'{k:+d}季' if k else '當季'] = Cf[en[i + k], m] / Cf[en[i + k - 1], m] - 1
    w['季底→公布'] = Cf[a, m] / Cf[en[i], m] - 1
    for h in (20, 60):
        if a + 1 + h < T: w[f'公布後{h}日'] = op(a + 1 + h, m) / op(a + 1, m) - 1
    for k, v in w.items(): c = np.isfinite(v) & (v != 0); o[k] = np.corrcoef(rk(v[c]), rk(G[i, m][c]))[0, 1]; q5 = np.ceil(g * 5); o['D' + k] = np.nanmean(v[q5 == 5]) - np.nanmean(v[q5 == 1])
    o['營收年增'] = np.corrcoef(rk(RG[i, m]), g)[0, 1]; pr = [w[k] for k in ('-1季', '當季', '季底→公布') if k in w]
    if '公布後60日' in w and len(pr) == 3: A = np.column_stack([np.ones(len(m)), *[rk(v) for v in pr], rk(RG[i, m])]); f = lambda y: y - A @ np.linalg.lstsq(A, y, rcond=None)[0]; o['淨公布後60日'] = np.corrcoef(f(g), f(rk(w['公布後60日'])))[0, 1]
    rows.append(o)
F = pd.DataFrame(rows); print(f'{len(F)} 季、每季 {F.n.mean():.0f} 檔')
def ci(v, y): d_ = pd.DataFrame(dict(v=v, y=y)).dropna(); M = d_.groupby('y').v.agg(['sum', 'size']).to_numpy(); z = [M[ix].sum(0) for ix in rg.integers(0, len(M), (4000, len(M)))]; z = np.array(z); return np.percentile(z[:, 0] / z[:, 1], [2.5, 97.5])
for c in ('-4季', '-3季', '-2季', '-1季', '當季', '季底→公布', '公布後20日', '公布後60日', '淨公布後60日', '營收年增'):
    v = F[c]; l, h = ci(v, F.y); e = F.y <= 2014; ds = '' if 'D' + c not in F else f'｜年增最高 1/5 − 最低 1/5 漲幅差 {F["D" + c].mean() * 100:+.1f} 點（{F["D" + c][e].mean() * 100:+.1f}／{F["D" + c][~e].mean() * 100:+.1f}）'; print(f'  {c}：IC {v.mean():+.3f}（{l:+.3f}～{h:+.3f}；{v[e].mean():+.3f}／{v[~e].mean():+.3f}）{ds}')
print('\nX1／營收池：訊號前後各一年的股價，和「訊號後四季獲利成長」的關係'); TT = pd.DataFrame(NI).rolling(4, min_periods=4).sum().to_numpy(); R = []
for t in [t for t in X.rd if dt[t] >= pd.Timestamp('2005-06-01') and t + 251 < T]:
    k = int(qi.searchsorted(dt[t], side='right')) - 1
    if k + 4 >= len(qi) or k < 3: continue
    j = np.nonzero(U[t] & np.isfinite(R4[t]))[0]; top = j[R4[t, j] >= np.quantile(R4[t, j], .9)]; xl = set(np.asarray(X.lists(t)).tolist()); s_ = top[odd[top]]; s_ = s_[X.V[t + 1, s_]]; b, a = TT[k, s_], TT[k + 4, s_]; q = pd.DataFrame(dict(t=t, y=dt[t].year, x1=[z in xl for z in s_], g=np.where(b > 0, a / np.where(b > 0, b, 1) - 1, np.nan), **{f'前{h}': Cf[t, s_] / Cf[t - h, s_] - 1 for h in (250, 120, 60)}, **{f'後{h}': op(t + 1 + h, s_) / op(t + 1, s_) - 1 for h in (60, 120, 250)})); q['後121～250'] = (1 + q['後250']) / (1 + q['後120']) - 1; R.append(q)
R = pd.concat(R)
for nm, D in (('營收池', R), ('X1', R[R.x1])):
    D = D.dropna(subset=['g']); D = D[D.groupby('t').g.transform('size') >= 5]; print(nm, '；'.join(f'{c} {D.groupby("t").apply(lambda q: q.g.rank().corr(q[c].rank())).mean():+.2f}' for c in ('前250', '前120', '前60', '後60', '後120', '後121～250', '後250')))
    for l, m in (('衰退', D.g < 0), ('成長 0～20%', (D.g >= 0) & (D.g < .2)), ('成長 20～100%', (D.g >= .2) & (D.g < 1)), ('成長 >100%', D.g >= 1)): print(f'   {l}：訊號前一年中位 {D[m]["前250"].median() * 100:+.0f}%、後一年中位 {D[m]["後250"].median() * 100:+.0f}%（{m.sum()} 筆）')
