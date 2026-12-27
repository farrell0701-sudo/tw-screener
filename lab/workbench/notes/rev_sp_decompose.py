# 觀察 O-161：營收÷市值（便宜）一年 +13 點從哪來——使用者判斷：價值股均值回歸，且毛利率與獲利有增益
# 事前寫定：
#   A 拆解：log(1+一年含息漲幅) ＝ Δlog 近 12 月營收 ＋ Δlog 淨利率 ＋ 剩下（本益比變化）；虧損股另用兩段：營收成長 ＋ 營收倍數回升。高 1/5 − 低 1/5
#   B 兩種便宜：慣常＝自己前 1～5 年營收÷市值的 log 平均（至少 24 個月）；相對自己＝現在 log − 慣常。各自高 1/5 − 低 1/5，互相控制（橫斷面殘差）
#   C 過去漲跌：高、低組前 250／750 日報酬（均值回歸＝便宜是跌出來的）
#   「均值回歸」成立＝①回升段占高低差 >50% ②「相對自己」250 日 95% 不含 0、兩期同號（控制慣常後） ③高組前 750 日輸低組
#   D 增益：便宜組（高 1/5，另看高 1/3）內 毛利率年增升 − 降、獲利 >0 − 虧損、淨利年增升 − 降、毛利率高 − 低；一律用當時已公布財報（法定期限）；95% 不含 0、兩期同號＝有增益
#   E 分子換掉：營收、毛利、營業利益、淨利 ÷ 市值，250 日高 − 低
#   資料：奇數、2007（財報已公布者）～2023-11 訊號、報酬在 2024-11-24 以前、排除 2013～2014；年區塊（250 日重疊，區間偏窄）
from pathlib import Path
s = Path(__file__).with_name('rev_facets_map.py').read_text(encoding='utf-8'); exec(s[:s.index("rows, cond, mac, KEEP")]); from collections import defaultdict
fs2 = []
for y in range(2003, 2025):
    f = pd.read_parquet(M120.TWD / 'derived' / 'financials' / f'{y}.parquet'); fs2.append(f[(f.statement == 'income') & (f.type == 'GrossProfit')][['security_key', 'period_end', 'value']])
g_ = pd.concat(fs2); g_ = g_[g_.security_key.isin(set(keys))]; g_['period_end'] = pd.to_datetime(g_.period_end.astype(str)); GPq = g_[g_.period_end <= '2024-09-30'].pivot_table(index='period_end', columns='security_key', values='value', aggfunc='last').reindex(index=qi, columns=keys).to_numpy(float); t4 = lambda v: pd.DataFrame(v).rolling(4, min_periods=4).sum().to_numpy(); GP, OP, NT, RT = t4(GPq), t4(Qn('OperatingIncome')), TT, t4(RV); dls = [pd.Timestamp(dl(q)) for q in qi]
def bs(v, y): d_ = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); M = d_.groupby('y').v.agg(['sum', 'size']).to_numpy(); z = np.array([M[ix].sum(0) for ix in rg.integers(0, len(M), (3000, len(M)))]); z = z[:, 0] / z[:, 1]; return d_.v.mean(), *np.percentile(z, [2.5, 97.5]), d_.v[d_.y <= 2015].mean(), d_.v[d_.y > 2015].mean()
fm = lambda b, k=100, p=1: f'{b[0] * k:+.{p}f}（{b[1] * k:+.{p}f}～{b[2] * k:+.{p}f}；{b[3] * k:+.{p}f}／{b[4] * k:+.{p}f}）'
hl = lambda r, z: np.nanmean(z[r > .8]) - np.nanmean(z[r <= .2]); SPH, o = {}, defaultdict(list); lab_all = []
allm = [i for i in range(36, n - 1)]; A2 = {i: DAY(mi[i + 1].start_time + pd.Timedelta(days=9)) for i in allm}; days = {dt[a].date().isoformat(): i for i, a in A2.items()}; LS = np.full((n, len(keys)), np.nan); pos_ = {k: ix for ix, k in enumerate(sid)}
for f in sorted(glob.glob('/home/claude/tw-data-v1.1.1/staged/TaiwanStockMarketValue/**/*.parquet', recursive=True)):
    z = pd.read_parquet(f, columns=['date', 'stock_id', 'market_value']); z['date'] = z.date.astype(str).str[:10]; z = z[z.date.isin(days)]
    for k, g in z.groupby('date'): i = days[k]; LS[i] = np.log(S12[i] / g.set_index(g.stock_id.astype(str)).market_value.groupby(level=0).last().reindex(sid).to_numpy(float))
LS[~np.isfinite(LS)] = np.nan; own = ro(sh(LS, 12), 48, 'mean', 24)
def res(a, b): k = np.isfinite(a) & np.isfinite(b); e = np.full(len(a), np.nan); M_ = np.column_stack([np.ones(k.sum()), b[k]]); e[k] = a[k] - M_ @ np.linalg.lstsq(M_, a[k], rcond=None)[0]; return e
for i in allm:
    a = A2[i]; yr = dt[a].year
    if yr < 2007 or yr in (2013, 2014) or a + 251 >= T: continue
    j = np.nonzero(U[a] & odd & X.V[a + 1] & (X.OA[a + 1] > 0) & np.isfinite(LS[i]))[0]
    if len(j) < 100: continue
    ret = op(a + 251, j) / op(a + 1, j) - 1; ex = ret - np.nanmean(ret); r60 = op(a + 61, j) / op(a + 1, j) - 1; r = rk(LS[i, j]); hi, lo = r > .8, r <= .2; k = max([q for q in range(len(qi)) if dls[q] <= dt[a]], default=-1); o['y'].append(yr); ad = lambda c, v: o[c].append(v)
    lr = np.log1p(ret); i2 = i + 12; gs = np.log(S12[i2, j] / S12[i, j]) if i2 < n and yr != 2012 else np.full(len(j), np.nan); gs = np.where(np.abs(gs) < 2, gs, np.nan); ok = np.isfinite(gs) & np.isfinite(lr)
    for c, v in (('A總', lr), ('A營收成長', gs), ('A倍數回升', lr - gs)): z = np.where(ok, v, np.nan); ad(c, hl(r, z)); ad(c + '高', np.nanmedian(z[hi])); ad(c + '低', np.nanmedian(z[lo]))
    kk = k; b0, b1 = (NT[kk, j] / RT[kk, j], NT[kk + 4, j] / RT[kk + 4, j]) if kk >= 0 and kk + 4 < len(qi) else (np.full(len(j), np.nan),) * 2; ad('淨利率高', np.nanmedian(b0[hi])); ad('淨利率低', np.nanmedian(b0[lo])); ad('淨利率變高', np.nanmedian((b1 - b0)[hi])); ad('淨利率變低', np.nanmedian((b1 - b0)[lo]))
    pm = np.where((b0 > 0) & (b1 > 0), np.log(np.where(b1 > 0, b1, 1) / np.where(b0 > 0, b0, 1)), np.nan); pm = np.where(np.abs(pm) < 3, pm, np.nan); ok2 = ok & np.isfinite(pm)
    for c, v in (('P總', lr), ('P營收成長', gs), ('P利潤率', pm), ('P本益比', lr - gs - pm)): ad(c, hl(r, np.where(ok2, v, np.nan)))
    ad('P樣本', ok2.mean()); own_, dev = own[i, j], LS[i, j] - own[i, j]; m_ = np.isfinite(own_); xx = np.where(m_, ex, np.nan)
    for c, v in (('B全部', np.where(m_, LS[i, j], np.nan)), ('B慣常', own_), ('B相對自己', dev), ('B慣常淨', res(rk(own_), rk(dev))), ('B相對淨', res(rk(dev), rk(own_)))): q = rk(v); ad(c, hl(q, xx)); ad(c + '高組', np.nanmean(xx[q > .8]))
    for h in (250, 750): p_ = Cf[a, j] / Cf[a - h, j] - 1 if a >= h else np.full(len(j), np.nan); ad(f'C{h}高', np.nanmedian(p_[hi])); ad(f'C{h}低', np.nanmedian(p_[lo])); lp = np.log1p(p_); ad(f'C{h}', hl(r, np.where(np.isfinite(lp), lp, np.nan)))
    gm, gm0 = (GP[k, j] / RT[k, j], GP[k - 4, j] / RT[k - 4, j]) if k >= 4 else (np.full(len(j), np.nan),) * 2; nt, nt0 = (NT[k, j], NT[k - 4, j]) if k >= 4 else (np.full(len(j), np.nan),) * 2; ad('財報', np.isfinite(gm).mean())
    for tag, H_ in (('1/5', hi), ('1/3', r > 2 / 3), ('貴1/3', r <= 1 / 3), ('全部', np.ones(len(j), bool))):
        md = np.nanmedian(gm[H_]) if np.isfinite(gm[H_]).any() else np.nan
        for c, u1, u0 in (('毛利率升−降', gm > gm0, gm <= gm0), ('毛利率高−低', gm > md, gm <= md), ('獲利−虧損', nt > 0, nt <= 0), ('淨利增−減', nt > nt0, nt <= nt0)):
            u1, u0 = H_ & u1, H_ & u0; ad(f'D{tag}{c}', np.nanmean(ex[u1]) - np.nanmean(ex[u0]) if min(u1.sum(), u0.sum()) >= 5 else np.nan); ad(f'D{tag}{c}好', np.nanmean(ex[u1]) if u1.sum() >= 5 else np.nan); ad(f'D{tag}{c}跌', np.nanmean(ret[u1] <= -.3) - np.nanmean(ret[u0] <= -.3) if min(u1.sum(), u0.sum()) >= 5 else np.nan)
        z = H_ & (gm > gm0) & (nt > nt0) & (nt > 0); ad(f'D{tag}三好', np.nanmean(ex[z]) if z.sum() >= 5 else np.nan)
    mv = S12[i, j] / np.exp(LS[i, j])
    for c, v in (('營收', S12[i, j]), ('毛利', GP[k, j] if k >= 0 else gm), ('營業利益', OP[k, j] if k >= 0 else gm), ('淨利', NT[k, j] if k >= 0 else gm)): v = np.where(np.isfinite(gm) & np.isfinite(nt), v / mv, np.nan); q = rk(v); ad('E' + c, hl(q, ex)); ad('E' + c + '高', np.nanmean(ex[q > .8])); ad('E60' + c, hl(q, r60 - np.nanmean(r60)))
    q = rk(LS[i, j]) + rk(GP[k, j] / mv if k >= 0 else gm); ad('E營收＋毛利', hl(rk(q), ex)); ad('E營收＋毛利高', np.nanmean(ex[rk(q) > .8]))
O = pd.DataFrame(o); b = lambda c: bs(O[c], O.y); print(f'{len(O)} 個月、財報可用 {O.財報.mean():.0%}')
print('\nA 一年漲幅拆解（log，高 − 低）'); tot = O.A總.mean(); [print(f'  {c[1:]} {fm(b(c))}' + (f'＝{O[c].mean() / tot:.0%}' if c != 'A總' else '') + f'｜中位 高組 {O[c + "高"].mean() * 100:+.1f}、低組 {O[c + "低"].mean() * 100:+.1f}') for c in ('A總', 'A營收成長', 'A倍數回升')]; print(f'  淨利率中位：高組 {O.淨利率高.mean():.1%}、低組 {O.淨利率低.mean():.1%}；之後一年變化 高 {O.淨利率變高.mean() * 100:+.2f} 點、低 {O.淨利率變低.mean() * 100:+.2f} 點'); tp = O.P總.mean(); print(f'  前後都獲利者（{O.P樣本.mean():.0%}）：', '；'.join(f'{c[1:]} {fm(b(c))}' + (f'＝{O[c].mean() / tp:.0%}' if c != 'P總' else '') for c in ('P總', 'P營收成長', 'P利潤率', 'P本益比')))
print('\nB 兩種便宜（250 日，減股池）'); [print(f'  {l} 高−低 {fm(b(c))}、高組 {fm(b(c + "高組"))}') for c, l in (('B全部', '營收÷市值（有 2 年以上歷史者）'), ('B慣常', '慣常便宜'), ('B相對自己', '比自己過去便宜'), ('B慣常淨', '慣常便宜（控制相對自己）'), ('B相對淨', '比自己過去便宜（控制慣常）'))]
print('\nC 過去漲跌（中位）'); [print(f'  前 {h} 日：便宜組 {O[f"C{h}高"].mean() * 100:+.0f}%、貴組 {O[f"C{h}低"].mean() * 100:+.0f}%；log 差 {fm(b(f"C{h}"))}') for h in (250, 750)]
print('\nD 毛利率與獲利的增益（250 日）')
for tag in ('1/5', '1/3', '貴1/3', '全部'): print(f'  {"便宜 " if tag[0] == "1" else ""}{tag}：' + '｜'.join(f'{c} {fm(b(f"D{tag}{c}"))}、好的一邊贏股池 {O[f"D{tag}{c}好"].mean() * 100:+.1f}、跌≥30% 差 {O[f"D{tag}{c}跌"].mean() * 100:+.1f}' for c in ('毛利率升−降', '毛利率高−低', '獲利−虧損', '淨利增−減')) + f'｜毛利率升＋淨利增＋獲利 {fm(b(f"D{tag}三好"))}')
print('\nE 分子換掉（同一批股票）'); [print(f'  {c}÷市值：60 日 {fm(b("E60" + c)) if "E60" + c in O else "—"}｜250 日 {fm(b("E" + c))}、高組 {O["E" + c + "高"].mean() * 100:+.1f}') for c in ('營收', '毛利', '營業利益', '淨利', '營收＋毛利')]
