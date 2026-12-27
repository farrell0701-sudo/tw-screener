# 觀察 O-159：月營收的面向地圖（使用者：先挖營收資訊、不針對 X1）——14 個面向用同一把尺
# 事前寫定：
#   面向：成長（單月、近 3 月、近 12 月年增、兩年成長）、低基期（去年同月年增取負）、變化（加速、驚喜）、位置（創高 R4）、季節（扣同月平均的月增、下月／下 3 月預期季節性）、品質（年增穩定、連續成長月數）、轉折（近 3 月年增連 6 月負後轉正／連 6 月正後轉負）、評價（近 12 月營收÷市值）
#   訊號日 a＝次月 10 日前最後交易日；a+1 開盤買；橫斷面排名，高 1/5 − 低 1/5；另報高組、低組各自減股池
#   三問：①之後 20／60／120／250 日股價 ②與未來 3 月營收年增、未來四季獲利成長的排名相關 ③增量＝扣掉年增、創高、驚喜排名後的殘差分組，60 日
#   「值得深挖」＝①60 日兩期同號、95% 不含 0，且 ③95% 不含 0、兩期同號。純地圖，不提名規則
#   四、哪類股票的營收資訊最有用：營收綜合分（年增、創高、驚喜排名平均）在市值、成交額、離高、前 120 日漲幅、波動三分組內的 60 日高低差
#   五、總體營收：營收年增 >0 的公司占比、中位年增、占比 3 個月變化 → 加權報酬指數之後 20／60／120 日
#   資料：奇數、訊號 2007-01 起、報酬在 2024-11-24 以前；排除 2013～2014 訊號（合併營收口徑，年增假訊號）；股池＝a 日 U；年區塊 95%；兩期 2007–15／2016–24
import glob
from pathlib import Path
s = Path(__file__).with_name('profit_lead_lag.py').read_text(encoding='utf-8'); exec(s[:s.index("rk = lambda v")])
rk = lambda v: pd.Series(v).rank(pct=True).to_numpy(); rg = np.random.default_rng(159); DAY = lambda q: int(dt.searchsorted(pd.Timestamp(q).normalize(), side='right')) - 1; warn = np.seterr(all='ignore')
m = pd.read_parquet(M120.TWD / 'derived' / 'month_revenue.parquet'); m = m[m.security_key.isin(set(keys))]; m['p'] = pd.PeriodIndex([f'{a}-{b:02d}' for a, b in zip(m.revenue_year, m.revenue_month)], freq='M'); mi = pd.period_range('2002-01', '2024-10', freq='M'); R = m.pivot_table(index='p', columns='security_key', values='revenue', aggfunc='last').reindex(index=mi, columns=keys).to_numpy(float).copy(); R[~(R > 0)] = np.nan; n = len(mi)
sh = lambda v, k: np.vstack([np.full((k, v.shape[1]), np.nan), v[:-k]]) if k > 0 else v; ro = lambda v, k, f, mp=None: getattr(pd.DataFrame(v).rolling(k, min_periods=mp or k), f)().to_numpy()
S3, S12 = ro(R, 3, 'sum'), ro(R, 12, 'sum'); y1, y3, y12, y24 = [np.clip(a / b - 1, -1, 5) for a, b in ((R, sh(R, 12)), (S3, sh(S3, 12)), (S12, sh(S12, 12)), (R, sh(R, 24)))]; lg = np.log(R); mm = lg - sh(lg, 1); hist = lambda v, off: np.where(np.isfinite(st := np.stack([sh(v, 12 * k - off) for k in range(1, 6)])).sum(0) >= 3, np.nanmean(st, 0), np.nan); q3 = np.log(S3) - sh(np.log(S3), 3); neg, pos = (y3 < 0).astype(float), (y3 > 0).astype(float); st_ = np.zeros_like(R)
for i in range(1, n): st_[i] = np.where(y1[i] > 0, st_[i - 1] + 1, 0)
FT = {'單月年增': y1, '近3月年增': y3, '近12月年增': y12, '兩年成長': y24, '低基期（去年同月衰退）': -sh(y1, 12), '年增加速': y3 - sh(y3, 3), '年增驚喜': (y1 - sh(ro(y1, 12, 'mean', 10), 1)) / sh(ro(y1, 12, 'std', 10), 1), '營收創高': S3 / sh(ro(S3, 24, 'max'), 1) - 1, '季節調整後月增': mm - hist(mm, 0), '下月旺季': hist(mm, 1), '下3月旺季': hist(q3, 3), '年增穩定': -ro(y1, 12, 'std'), '連續成長月數': np.where(np.isfinite(y1), np.minimum(st_, 36), np.nan)}
UPT = np.where((y3 > 0) & (sh(ro(neg, 6, 'sum'), 1) == 6), 1., np.where(np.isfinite(y3), 0, np.nan)); DNT = np.where((y3 < 0) & (sh(ro(pos, 6, 'sum'), 1) == 6), 1., np.where(np.isfinite(y3), 0, np.nan))
TT = pd.DataFrame(NI).rolling(4, min_periods=4).sum().to_numpy(); months = [i for i in range(60, n - 1) if mi[i].year >= 2006 and mi[i].year not in (2013, 2014)]; A = {i: DAY(mi[i + 1].start_time + pd.Timedelta(days=9)) for i in months}; days = {dt[a].date().isoformat(): a for a in A.values()}; MV = {}
for f in glob.glob('/home/claude/tw-data-v1.1.1/staged/TaiwanStockMarketValue/**/*.parquet', recursive=True):
    z = pd.read_parquet(f, columns=['date', 'stock_id', 'market_value']); z['date'] = z.date.astype(str).str[:10]; z = z[z.date.isin(days)]; [MV.__setitem__(days[k], g.set_index(g.stock_id.astype(str)).market_value.groupby(level=0).last()) for k, g in z.groupby('date')]
sid = np.asarray(d.sid).astype(str); f_ = lambda nm, **k: np.asarray(wb.f(nm, **k).a, float); AMT, ATR, R120 = f_('amt', n=20), f_('atrp', n=20), f_('ret', n=120); H = (20, 60, 120, 250); rows, cond, mac, KEEP = [], [], [], []
def hl(v, z): return np.nanmean(z[v > .8]) - np.nanmean(z[v <= .2])
for i in months:
    a = A[i]
    if dt[a] < pd.Timestamp('2007-01-01') or a + 21 >= T: continue
    j = np.nonzero(U[a] & odd & X.V[a + 1] & (X.OA[a + 1] > 0) & np.isfinite(y1[i]))[0]; mv = MV[a].reindex(sid[j]).to_numpy(float) if a in MV else np.full(len(j), np.nan); k = int(qi.searchsorted(dt[a], side='right')) - 1; yr = dt[a].year
    w = {h: op(a + 1 + h, j) / op(a + 1, j) - 1 for h in H if a + 1 + h < T}; w = {h: v - np.nanmean(v) for h, v in w.items()}; nr = y3[i + 3, j] if i + 3 < n else np.full(len(j), np.nan); b, c = (TT[k, j], TT[k + 4, j]) if 0 <= k and k + 4 < len(qi) else (np.full(len(j), np.nan),) * 2; np4 = (c - b) / ((abs(c) + abs(b)) / 2); base = {q: rk(FT[q][i, j]) for q in ('單月年增', '營收創高', '年增驚喜')}; ft = {q: v[i, j] for q, v in FT.items()}; ft['營收÷市值'] = S12[i, j] / mv
    for q, v in ft.items():
        r = rk(v); ok = np.isfinite(r)
        if ok.sum() < 100: continue
        o = dict(k=q, y=yr, n=ok.sum()); [o.update({f'd{h}': hl(r, z), f't{h}': np.nanmean(z[r > .8]), f'b{h}': np.nanmean(z[r <= .2])}) for h, z in w.items()]; o['rev'] = pd.Series(r).corr(pd.Series(nr).rank()); o['np'] = pd.Series(r).corr(pd.Series(np4).rank())
        if 60 in w: o['L'] = np.nanmean(np.where(np.isfinite(w[60]), w[60] <= -.2, np.nan)[r > .8]) - np.nanmean((w[60] <= -.2)[ok]); o['Rt'] = np.nanmean((w[60] >= .3)[r > .8]) - np.nanmean((w[60] >= .3)[ok]); B_ = [np.ones(len(j))] + [x for q2, x in base.items() if q2 != q]; M_ = np.column_stack(B_); g = np.isfinite(M_).all(1) & ok; e = np.full(len(j), np.nan); e[g] = r[g] - M_[g] @ np.linalg.lstsq(M_[g], r[g], rcond=None)[0]; o['inc'] = hl(rk(e), w[60])
        rows.append(o)
    for q, v in (('谷底轉正', UPT[i, j]), ('高峰轉負', DNT[i, j])):
        o = dict(k=q, y=yr, n=(v == 1).sum())
        if (v == 1).sum() >= 3: [o.update({f'd{h}': np.nanmean(z[v == 1]) - np.nanmean(z[v == 0]), f't{h}': np.nanmean(z[v == 1])}) for h, z in w.items()]; o['rev'] = np.nanmean(rk(nr)[v == 1]) - .5; o['np'] = np.nanmean(rk(np4)[v == 1]) - .5
        rows.append(o)
    KEEP.append(dict(i=i, a=a, j=j, yr=yr, w=w, mv=mv, sp=ft['營收÷市值'], sea=ft['下3月旺季'], y=ft['單月年增'], su=ft['年增驚喜'], rec=ft['營收創高'], dh=DH[a, j], ind=np.asarray(d.industry)[j]))
    if 60 in w:
        sc = rk(np.mean(list(base.values()), 0)); z = w[60]
        for nm, v in (('市值', mv), ('成交額', AMT[a, j]), ('離 250 日高（遠→近）', DH[a, j]), ('前 120 日漲幅', R120[a, j]), ('波動 ATR%', ATR[a, j])):
            t3 = np.ceil(rk(v) * 3)
            for g in (1, 2, 3): q = t3 == g; r = rk(np.where(q, sc, np.nan)); cond.append(dict(k=nm, g=int(g), y=yr, d=hl(r, z), t=np.nanmean(z[r > .8]), b=np.nanmean(z[r <= .2]), al=np.nanmean(z[q])))
    pool = U[a] & odd & np.isfinite(y1[i]); px = np.asarray(d.taiex_tr, float); mac.append(dict(i=i, y=yr, 占比=(y1[i][pool] > 0).mean(), 中位年增=np.median(y1[i][pool]), 前60=px[a] / px[a - 60] - 1, **{f'm{h}': px[a + 1 + h] / px[a + 1] - 1 for h in (20, 60, 120) if a + 1 + h < T}))
F, C, Mx = pd.DataFrame(rows), pd.DataFrame(cond), pd.DataFrame(mac)
def ci(q, c): d_ = q[['y', c]].dropna(); M = d_.groupby('y')[c].agg(['sum', 'size']).to_numpy(); z = np.array([M[ix].sum(0) for ix in rg.integers(0, len(M), (3000, len(M)))]); z = z[:, 0] / z[:, 1]; return d_[c].mean(), *np.percentile(z, [2.5, 97.5]), d_[c][d_.y <= 2015].mean(), d_[c][d_.y > 2015].mean()
fm = lambda b, k=100, p=1: f'{b[0] * k:+.{p}f}（{b[1] * k:+.{p}f}～{b[2] * k:+.{p}f}；{b[3] * k:+.{p}f}／{b[4] * k:+.{p}f}）'; good = lambda b: b[1] * b[2] > 0 and b[3] * b[4] > 0
print(f'{F[F.k == "單月年增"].shape[0]} 個月、每月 {F[F.k == "單月年增"].n.mean():.0f} 檔\n一～三、面向地圖（高 1/5 − 低 1/5，減股池；點）')
for q in F.k.unique():
    g = F[F.k == q]; b60 = ci(g, 'd60'); inc = ci(g, 'inc') if 'inc' in g and g.inc.notna().any() else None; print(f'  {q}：20 日 {g.d20.mean() * 100:+.1f}｜60 日 {fm(b60)}｜120 日 {g.d120.mean() * 100:+.1f}｜250 日 {g.d250.mean() * 100:+.1f}｜60 日高組 {g.t60.mean() * 100:+.1f}' + (f'、低組 {g.b60.mean() * 100:+.1f}｜高組左尾 {g.L.mean() * 100:+.1f}、右尾 {g.Rt.mean() * 100:+.1f}｜預告 3 月後營收 {g.rev.mean():+.2f}、一年獲利 {g.np.mean():+.2f}｜增量 60 日 {fm(inc)}' if inc else f'｜每月 {g.n.mean():.0f} 檔｜之後營收排名 {g.rev.mean():+.2f}、獲利 {g.np.mean():+.2f}') + ('  ★值得深挖' if inc and good(b60) and good(inc) else ''))
print('\n四、哪類股票的營收資訊最有用（綜合分，60 日高低差；1＝最低 1/3、3＝最高 1/3）')
for q in C.k.unique(): print(f'  {q}：', '｜'.join(f'{g} {fm(ci(C[(C.k == q) & (C.g == g)], "d"))} 高組 {C[(C.k == q) & (C.g == g)].t.mean() * 100:+.1f} 低組 {C[(C.k == q) & (C.g == g)].b.mean() * 100:+.1f}' for g in (1, 2, 3)))
Mx['占比3月變化'] = Mx.占比 - Mx.占比.shift(3).where(Mx.i - Mx.i.shift(3) == 3); print('\n五、總體營收 → 加權報酬指數'); print(f'  占比平均 {Mx.占比.mean():.0%}（{Mx.占比.min():.0%}～{Mx.占比.max():.0%}）；和前 60 日大盤相關 {Mx.占比.corr(Mx.前60):+.2f}、3 月變化 {Mx.占比3月變化.corr(Mx.前60):+.2f}')
for q in ('占比', '中位年增', '占比3月變化'):
    for h in (20, 60, 120): z = Mx.dropna(subset=[q, f'm{h}']); t3 = pd.qcut(z[q], 3, labels=False); e = [z[(z.y <= 2015) == f] for f in (True, False)]; print(f'  {q} → {h} 日：低／中／高 {"／".join(f"{z[f"m{h}"][t3 == g].mean() * 100:+.1f}" for g in range(3))}%；相關 {z[q].corr(z[f"m{h}"]):+.2f}（{e[0][q].corr(e[0][f"m{h}"]):+.2f}／{e[1][q].corr(e[1][f"m{h}"]):+.2f}）')

# 六、看完地圖後的查核（非事前）：①年增 vs 驚喜 2×2 ②營收÷市值：市值內、250 日、和離高／驚喜的關係 ③旺季：產業內（現況分類）④總體營收：區塊抽樣與獨立段數
print('\n六、查核'); r1 = lambda v: pd.Series(v).rank(pct=True).to_numpy(); Z = []
for K in KEEP:
    w, y_, su = K['w'], r1(K['y']), r1(K['su']); sp, sea, sz = r1(K['sp']), r1(K['sea']), np.ceil(r1(K['mv']) * 3); o = dict(y=K['yr'], m=mi[K['i']].month)
    for h in (60, 250):
        if h not in w: continue
        z = w[h]; o |= {f'HH{h}': np.nanmean(z[(y_ > .67) & (su > .67)]), f'HL{h}': np.nanmean(z[(y_ > .67) & (su <= .33)]), f'LH{h}': np.nanmean(z[(y_ <= .5) & (su > .67)]), f'LL{h}': np.nanmean(z[(y_ <= .33) & (su <= .33)]), f'sp{h}': hl(sp, z), f'spT{h}': np.nanmean(z[sp > .8]), f'spX{h}': np.nanmean(z[(sp > .8) & (su > .67)]), f'spY{h}': np.nanmean(z[(sp <= .2) & (su > .67)])}
        for g in (1, 2, 3): o[f'sp{h}_{g}'] = hl(r1(np.where(sz == g, K['sp'], np.nan)), z)
        q = pd.DataFrame(dict(g=K['ind'], v=K['sea'], sp=K['sp'], z=z)); cnt = q.groupby('g').v.transform('count'); vv = np.where(cnt >= 10, q.groupby('g').v.rank(pct=True), np.nan); zz = (q.z - q.groupby('g').z.transform('mean')).to_numpy(); o[f'sea{h}i'] = hl(vv, zz); o[f'sea{h}b'] = hl(sea, (q.groupby('g').z.transform('mean')).to_numpy()); o[f'sp{h}i'] = hl(np.where(cnt >= 10, q.groupby('g').sp.rank(pct=True), np.nan), zz)
    o |= dict(nHL=((y_ > .67) & (su <= .33)).sum(), nLH=((y_ <= .5) & (su > .67)).sum(), cdh=pd.Series(K['sp']).corr(pd.Series(K['dh']), method='spearman'), csu=pd.Series(K['sp']).corr(pd.Series(K['su']), method='spearman'), cmv=pd.Series(K['sp']).corr(pd.Series(K['mv']), method='spearman')); Z.append(o)
Z = pd.DataFrame(Z)
for h in (60, 250): print(f'  {h} 日｜年增高・驚喜高 {fm(ci(Z, f"HH{h}"))}｜年增高・驚喜低 {fm(ci(Z, f"HL{h}"))}｜年增低・驚喜高 {fm(ci(Z, f"LH{h}"))}｜都低 {fm(ci(Z, f"LL{h}"))}'); print(f'  {h} 日｜營收÷市值 高−低 {fm(ci(Z, f"sp{h}"))}、高組 {fm(ci(Z, f"spT{h}"))}；市值小／中／大內 {" ".join(fm(ci(Z, f"sp{h}_{g}")) for g in (1, 2, 3))}；產業內 {fm(ci(Z, f"sp{h}i"))}；便宜＋驚喜 {fm(ci(Z, f"spX{h}"))} vs 貴＋驚喜 {fm(ci(Z, f"spY{h}"))}'); print(f'  {h} 日｜下 3 月旺季：產業內 {fm(ci(Z, f"sea{h}i"))}、產業之間 {fm(ci(Z, f"sea{h}b"))}')
print(f'  每月檔數 年增高・驚喜低 {Z.nHL.mean():.0f}、年增低・驚喜高 {Z.nLH.mean():.0f}；營收÷市值 與離高 {Z.cdh.mean():+.2f}、驚喜 {Z.csu.mean():+.2f}、市值 {Z.cmv.mean():+.2f}')
q = Mx.dropna(subset=['占比', 'm120']); lo = q.占比 <= q.占比.quantile(1 / 3); seg = (lo != lo.shift()).cumsum()[lo]; print('  營收最差 1/3 的月份分成', seg.nunique(), '段：', '、'.join(f'{mi[g.i.iloc[0]]}～{mi[g.i.iloc[-1]]}（{len(g)} 月，之後 120 日 {g.m120.mean() * 100:+.0f}%）' for _, g in q[lo].groupby(seg)))
L_ = 24; V = q[['占比', 'm120']].to_numpy(); nn = len(V); zz = [np.corrcoef(V[np.concatenate([(np.arange(L_) + s0) % nn for s0 in rg.integers(0, nn, nn // L_ + 1)])[:nn]].T)[0, 1] for _ in range(4000)]; print(f'  占比 vs 之後 120 日大盤 相關 {np.corrcoef(V.T)[0, 1]:+.2f}，24 月區塊 95% {np.percentile(zz, 2.5):+.2f}～{np.percentile(zz, 97.5):+.2f}；控制前 60 日漲跌後 {pd.Series(V[:, 0] - np.polyval(np.polyfit(q.前60, V[:, 0], 1), q.前60)).corr(pd.Series(V[:, 1] - np.polyval(np.polyfit(q.前60, V[:, 1], 1), q.前60))):+.2f}')
# 七、市值資料有沒有缺下市公司（存活者偏誤）；改用「最後可得股數 × 價格」不可得，故以缺值者的報酬與最壞情況估計
print('\n七、市值覆蓋'); meta = B.P['meta']; dead = np.asarray(pd.to_datetime(meta.last_trade_date.astype(str), errors='coerce') < pd.Timestamp('2026-10-01')); print('  主檔欄位', [c for c in meta.columns][:16], '｜已下市檔數', dead.sum()); G_ = []
for K in KEEP:
    z = K['w'].get(250, np.full(len(K['j']), np.nan)); ms = ~np.isfinite(K['mv']); de = dead[K['j']]; G_.append(dict(y=K['yr'], 缺=ms.mean(), 下市者占比=de.mean(), 下市者缺=ms[de].mean() if de.any() else np.nan, 在市者缺=ms[~de].mean(), 缺者250=np.nanmean(z[ms]) if ms.sum() > 3 else np.nan, 下市者250=np.nanmean(z[de]) if de.any() else np.nan, 高組下市=de[r1(K['sp']) > .8].mean(), 低組下市=de[r1(K['sp']) <= .2].mean()))
G_ = pd.DataFrame(G_); print((G_.groupby('y').mean() * 100).round(1).to_string())
W_ = []
for K in KEEP:
    if 250 not in K['w']: continue
    z = K['w'][250]; v = np.where(np.isfinite(K['mv']), K['sp'], np.inf); r_ = r1(np.where(np.isinf(v), 1e12, v)); W_.append(dict(y=K['yr'], x=np.nanmean(z[r_ > .8]) - np.nanmean(z[r_ <= .2]), x60=np.nanmean(K['w'][60][r_ > .8]) - np.nanmean(K['w'][60][r_ <= .2]), med=np.nanmedian(z[r1(K['sp']) > .8]) - np.nanmedian(z[r1(K['sp']) <= .2])))
W_ = pd.DataFrame(W_); print('  最壞情況（缺市值者全放進高組）250 日', fm(ci(W_, 'x')), '、60 日', fm(ci(W_, 'x60')), '；中位數差（原版）', fm(ci(W_, 'med')))
