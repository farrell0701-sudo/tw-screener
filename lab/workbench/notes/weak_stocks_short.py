# 觀察 O-220：條件最差的股票，之後真的比較弱嗎？能不能當放空的那一邊（使用者 2026-12-31 同意；目的＝找和 X1＋SP 低相關、夏普夠高的來源）
# 【執行前覆盤，寫於看任何結果之前】
#   查舊：O-159（年增低且驚喜低 −2.4／−2.8、年增高但放慢 −1.6／−8.3、貴＋驚喜 −3.6：都是「減股池」，沒看絕對報酬、沒和大盤比）、M-474（極端輸家不回頭）、O-095（動能贏−輸有崩盤月）、M-275（汰弱）
#   自我反駁：①做多 X1／SP、空弱股，多方和 X1＋SP 同一批股票，相關可能 >0.40 → 要單獨看空方 ②空弱股若沒有比「直接空台指期」好就沒有意義 → 必須和大盤報酬指數比 ③弱股常是高波動小型股，會軋空（右尾）、也不一定有股票期貨可空
#   名單日 a＝每月 10 日收盤（非交易日用之後第一個交易日，L-311B）；a+1 開盤進、20 日與 50 日後開盤出；股池 U；奇數；2007～2024-11-24；排除 2013～2014 訊號（營收合併口徑）
#   六組（股池內排名）：
#     G1 營收弱＝R4 最低 10%（X1 營收池的反面）；G2 X1 反面＝G1 且威廉 50 日 ≥80（貼近低點）
#     G3 SP 反面＝驚喜最低 1/3 且最貴 1/3；G4 SP 反面＋離高遠＝G3 且離 250 日高 ≤−20%
#     G5 T_ld 最低 10%；G6 年增高但放慢＝年增最高 1/3 且驚喜最低 1/3（O-159）
#     參考：X1（R4 前 10%、威廉 <20、離高 ≤5%）、SP近高
#   可空範圍：①全股池 ②成交額前 1/3 ③有股票期貨且近 20 日日量中位 ≥50 口（名稱對照；2014 年起）
#   標準「可當空方」（六組各自；主長度 20 日，50 日並列）：①減大盤報酬指數 <0 且 95%（年區塊）上緣 <0 ②兩期（2007–15／2016–24）皆 <0 ③成交額前 1/3 內減大盤 兩期皆 <0 ④20 日平均 ≤ −0.5 點（付得起股票期貨成本的粗估）⑤50 日漲 ≥20% 的比例不高於股池 +3 點（軋空）
#   另報：每月「大盤 − 弱股」序列的夏普、和 X1＋SP 月報酬的相關、最差月；「X1＋SP近高 − 弱股」同樣兩個數字
#   事前預期：減股池為負 90%；六組至少一組全過 15%；減大盤 2016–24 為負的多於 2007–15（權值股帶動）；空方序列與 X1＋SP 相關 0.1～0.4
from pathlib import Path
s = Path(__file__).with_name('sp_ranking.py').read_text(encoding='utf-8'); exec(s[:s.index('for i in allm:')]); s0 = Path(__file__).with_name('rev_facets_map.py')
rng = np.random.default_rng(220); R4F = FT['營收創高']; TR = np.asarray(d.taiex_tr, float); wb_amt = f_('amt', n=20); sid = np.asarray(d.sid).astype(str)
# 股票期貨日量（名稱對照）
TT_ = '/home/claude/tw-data-v1.1.1/staged/'; i_ = pd.read_parquet(TT_ + 'TaiwanFutOptDailyInfo/all.parquet'); i_ = i_[i_.type.str.contains('Futures') & i_.code.str.fullmatch(r'[A-Z]{2}F') & ~i_.name.str.contains('小型|ETF')]; nm_ = pd.read_parquet(TT_ + 'TaiwanStockInfo/all.parquet').drop_duplicates('stock_id', keep='last'); n2s = {str(a).replace('*', '').strip(): str(b) for a, b in zip(nm_.stock_name, nm_.stock_id)}; code2sid = {c: n2s[k] for c, k in ((c, n.replace('期貨', '').strip()) for c, n in zip(i_.code, i_.name)) if k in n2s}
vv = []
for y in range(2010, 2025): q = pd.read_parquet(TT_ + f'TaiwanFuturesDaily/{y}.parquet', columns=['date', 'futures_id', 'contract_date', 'volume', 'trading_session']); q = q[(q.trading_session == 'position') & q.futures_id.isin(code2sid) & q.contract_date.astype(str).str.fullmatch(r'\d{6}')]; vv.append(q.groupby(['date', 'futures_id']).volume.sum().reset_index())
vv = pd.concat(vv); vv['sid'] = vv.futures_id.map(code2sid); vv['date'] = pd.to_datetime(vv.date); FV = vv.groupby(['date', 'sid']).volume.sum().unstack().rolling(20, min_periods=10).median(); print('股票期貨對上股票', len(set(code2sid.values()) & set(sid)), '檔')
rows = []; LDk = X.LD if hasattr(X, 'LD') else None
for i in allm:
    a = int(dt.searchsorted((mi[i] + 1).start_time + pd.Timedelta(days=9), side='left'))
    if a + 51 >= T or a < 300: continue
    yr = dt[a].year
    if yr < 2007 or yr in (2013, 2014) or dt[a + 51] > pd.Timestamp('2024-11-24'): continue
    j = np.nonzero(U[a] & odd & np.isfinite(y1[i]) & np.isfinite(R4F[i]))[0]; k = max([x for x in range(len(qi)) if dls[x] <= dt[a]], default=-1)
    if k < 0: continue
    mv = S12[i, j] / np.exp(LS[i, j]); val = rk(rk(LS[i, j]) + rk(GP[k, j] / mv)); su, r4, yy, tl = rk(S_[i, j]), rk(R4F[i, j]), rk(y1[i, j]), rk(TL[a, j]); hh, ll = np.nanmax(HI[a - 49:a + 1, j], 0), np.nanmin(LO[a - 49:a + 1, j], 0); wr = 100 * (hh - CL[a, j]) / np.where(hh > ll, hh - ll, np.nan); dh = DH[a, j]; b = X.V[a + 1, j] & (X.OA[a + 1, j] > 0) & ~X.OS[a + 1, j]; am = rk(wb_amt[a, j])
    fd = FV.index.searchsorted(dt[a], side='right') - 1; fv = FV.iloc[fd].reindex(sid[j]).to_numpy(float) if fd >= 0 else np.full(len(j), np.nan)
    D = dict(t=a, y=yr, j=j, b=b, am=am, fut=fv >= 50, G1=r4 <= .1, G2=(r4 <= .1) & (wr >= 80), G3=(su <= 1 / 3) & (val <= 1 / 3), G4=(su <= 1 / 3) & (val <= 1 / 3) & (dh <= -.2), G5=tl <= .1, G6=(yy > 2 / 3) & (su <= 1 / 3), X1=(r4 > .9) & (wr < 20) & (dh >= -.05), SPn=(su > .67) & (val > .67) & (dh >= -.05), al=np.ones(len(j), bool))
    for h in (20, 50): z = op(a + 1 + h, j) / op(a + 1, j) - 1; z = np.where(b, z, np.nan); D[f'r{h}'] = z; D[f'e{h}'] = z - np.nanmean(z); D[f'm{h}'] = z - (TR[a + h] / TR[a] - 1)
    rows.append(pd.DataFrame(D)[lambda z: z.b])
Q = pd.concat(rows, ignore_index=True); GN = {'G1': '營收弱 10%', 'G2': 'X1 反面', 'G3': 'SP 反面', 'G4': 'SP 反面＋離高遠', 'G5': 'T_ld 最低 10%', 'G6': '年增高但放慢', 'al': '（股池平均）', 'X1': '（X1）', 'SPn': '（SP近高）'}; Q.to_pickle(Path(__file__).resolve().parents[2] / 'cache/weak_short.pkl')
def bs2(v): z = pd.DataFrame(dict(v=v.to_numpy(float), y=dt[v.index].year)).dropna(); M = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([M[ix].sum(0) for ix in rng.integers(0, len(M), (4000, len(M)))]); w = w[:, 0] / w[:, 1]; return z.v.mean() * 100, np.percentile(w, 2.5) * 100, np.percentile(w, 97.5) * 100, z.v[z.y <= 2015].mean() * 100, z.v[z.y > 2015].mean() * 100, len(z)
FM = lambda b: f'{b[0]:+.2f}（{b[1]:+.2f}～{b[2]:+.2f}；{b[3]:+.2f}／{b[4]:+.2f}）'; mth = lambda D, c, mn=1: (lambda g: g['mean'][g['size'] >= mn])(D.dropna(subset=[c]).groupby('t')[c].agg(['mean', 'size']))
print(f'{Q.t.nunique()} 個月、每月 {len(Q) / Q.t.nunique():.0f} 檔\n組別｜每月檔數｜20 日 減股池｜20 日 減大盤｜20 日 絕對｜50 日 減股池｜50 日 減大盤｜50 日漲≥20%／跌≤−20%'); base = (Q.r50 >= .2).mean(), (Q.r50 <= -.2).mean(); V = {}
for g, n in GN.items():
    D = Q[Q[g]]; e = {c: bs2(mth(D, c)) for c in ('e20', 'm20', 'r20', 'e50', 'm50')}; L = Q[Q[g] & (Q.am > 2 / 3)]; F_ = Q[Q[g] & Q.fut]; l20, l50 = bs2(mth(L, 'm20')), bs2(mth(L, 'm50')); up = (D.r50 >= .2).mean(); V[g] = [e['m20'][2] < 0, max(e['m20'][3:5]) < 0, max(l20[3:5]) < 0, e['m20'][0] <= -.5, up <= base[0] + .03]
    f20 = bs2(mth(F_, 'm20', 2)) if len(F_) > 100 else None
    print(f'{n}｜{len(D) / Q.t.nunique():.0f}｜{FM(e["e20"])}｜{FM(e["m20"])}｜{e["r20"][0]:+.2f}（{e["r20"][3]:+.2f}／{e["r20"][4]:+.2f}）｜{FM(e["e50"])}｜{FM(e["m50"])}｜{up:.0%}／{(D.r50 <= -.2).mean():.0%}\n     成交額前 1/3：每月 {len(L) / Q.t.nunique():.0f} 檔 20 日減大盤 {FM(l20)}、50 日 {FM(l50)}' + (f'｜有股票期貨：{f20[5]} 個月、每月 {len(F_) / max(F_.t.nunique(), 1):.0f} 檔 20 日減大盤 {f20[0]:+.2f}（{f20[1]:+.2f}～{f20[2]:+.2f}）' if f20 else '') + ('' if g in ('al', 'X1', 'SPn') else '｜標準 ' + ''.join('✓' if x else '✗' for x in V[g])))
# 序列：每月（下一個名單日前）用 20 日報酬近似；和 X1＋SP 同窗報酬的相關
XS = pd.read_pickle(Path(__file__).resolve().parents[2] / 'cache/x1sp_daily.pkl')['組合']; cx = (1 + XS.reindex(pd.DatetimeIndex(dt[:T])).fillna(0)).cumprod().to_numpy(); W_ = lambda t, h=20: cx[t + h] / cx[t] - 1
print('\n每月 20 日的序列（未扣成本）：月夏普×√12｜和 X1＋SP 同窗相關｜最差月｜為正比例')
def ser(v, n): x = pd.Series([W_(t) for t in v.index], v.index); print(f'  {n}：{v.mean() / v.std() * 12 ** .5:.2f}（{v[dt[v.index].year <= 2015].mean() / v[dt[v.index].year <= 2015].std() * 12 ** .5:.2f}／{v[dt[v.index].year > 2015].mean() / v[dt[v.index].year > 2015].std() * 12 ** .5:.2f}）｜{v.corr(x):+.2f}｜{v.min() * 100:.1f}%（{str(dt[v.idxmin()])[:7]}）｜{(v > 0).mean():.0%}｜X1＋SP 最差 10% 月平均 {v[x <= x.quantile(.1)].mean() * 100:+.1f}%')
for g in ('G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'al'): ser(-mth(Q[Q[g]], 'm20'), f'大盤 − {GN[g]}'); 
lo = pd.concat([mth(Q[Q.X1], 'm20'), mth(Q[Q.SPn], 'm20')], axis=1).mean(axis=1); ser(lo, 'X1＋SP近高 − 大盤'); [ser((lo - mth(Q[Q[g]], 'm20')).dropna(), f'X1＋SP近高 − {GN[g]}') for g in ('G1', 'G3', 'G4', 'G5')]
