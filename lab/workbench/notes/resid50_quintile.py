"""觀察（奇數；使用者：只以過去 50 日殘差動能排序分 5 批，看未來 20／50 日超額，單看殘差動能的效果）
【執行前覆盤】接 O-192（230 日版、已知被 T_ld 涵蓋）；本項只做單因子分組，不控制其他因子。
定義：日報酬對 加權報酬指數＋股池等權 迴歸（過去 250 日、≥200 筆）得 b1、b2；殘差累計＝Σ(r−b1m1−b2m2)，最近 50 個交易日（t−49～t，≥40 筆，不略過）。
  甲（主）＝累計÷(殘差日標準差×√天數)；乙＝累計本身（不除波動）；對照＝過去 50 日總漲幅（同一窗口）。
股池＝工作台股池奇數；同日排名五等分（1 最低、5 最高）。報酬＝隔日開盤進、20／50 日後開盤出；超額＝減同日奇數股池平均；未扣成本（各批相同，來回約 0.77%）。左尾＝報酬扣 0.77% ≤−20%（50 日）、≤−15%（20 日）。
取樣：2005-01～2024-08 全部交易日，先日平均再跨日；年區塊 95%；另報 18 個每月起點、兩期。偶數與保留集不看。
標準（事前）：第 5 批 − 第 1 批 的 95% 不含 0、兩期同號、≥16／18 起點同號＝單因子有效。試 3 種 × 2 持有期＝6 個檢定，未修正。"""
s = open('resid_mom_signals.py', encoding='utf-8').read(); exec(s.split('def resid(W')[0])
W = {k: win(k, 249, 0) for k in S}; n = W['n']; cv = lambda p, a, b: W[p] - W[a] * W[b] / n
with np.errstate(all='ignore'):
    xx, yy, xy, xr, yr_, vv = cv('xx', 'x', 'x'), cv('yy', 'y', 'y'), cv('xy', 'x', 'y'), cv('xr', 'x', 'r'), cv('yr', 'y', 'r'), cv('rr', 'r', 'r'); D_ = xx * yy - xy ** 2; b1, b2 = (yy * xr - xy * yr_) / D_, (xx * yr_ - xy * xr) / D_; sd = np.sqrt((vv - b1 * xr - b2 * yr_) / (n - 3))
    q = {k: win(k, 49, 0) for k in ('n', 'r', 'x', 'y')}; own = q['r'] - b1 * q['x'] - b2 * q['y']; own[(n < 200) | (q['n'] < 40)] = np.nan; sc = own / (sd * np.sqrt(q['n']))
Cx = pd.DataFrame(np.asarray(d.C)[:, J]).ffill(limit=10); R50 = (Cx / Cx.shift(50) - 1).to_numpy().copy(); R50[~np.isfinite(own)] = np.nan
S.clear(); FW = {h: wb._fwd(h)[:, J] * 100. for h in (20, 50)}; lo, hi = dt.searchsorted(pd.Timestamp('2005-01-01')), dt.searchsorted(pd.Timestamp('2024-08-31'), side='right'); dd = np.arange(lo, hi); Y = np.asarray(dt.year)[dd]; kk = pd.Series(1, index=dt[dd]).groupby(dt[dd].to_period('M')).cumsum().to_numpy(); ys = np.unique(Y); rng = np.random.default_rng(1); IB = rng.integers(0, len(ys), (2000, len(ys)))
def ci(v):
    k = np.isfinite(v); a = np.array([v[k & (Y == y)].sum() for y in ys]); m = np.array([(k & (Y == y)).sum() for y in ys]); b = a[IB].sum(1) / m[IB].sum(1); return np.nanmean(v), np.quantile(b, .025), np.quantile(b, .975)
fm = lambda z: f'{z[0]:+.2f}（{z[1]:+.2f}～{z[2]:+.2f}）'; out = {}
base = um & np.isfinite(own); print('每日股票數中位', int(np.median(base[dd].sum(1))), '交易日', len(dd))
for nm, M in (('甲 殘差÷波動', sc), ('乙 殘差（不除波動）', own), ('對照 過去50日總漲幅', R50)):
    P = pd.DataFrame(np.where(base, M, np.nan)[dd]).rank(axis=1, pct=True).to_numpy()
    for h in (20, 50):
        F_ = np.where(base, FW[h], np.nan)[dd]; bm = np.nanmean(F_, 1)[:, None]; X_ = F_ - bm; cut = -20 if h == 50 else -15; rows = []
        def series(ng): g = np.ceil(P * ng).clip(1, ng); return g, [np.nanmean(np.where(g == i, X_, np.nan), 1) for i in range(1, ng + 1)]
        g, xs = series(5)
        for i in range(1, 6): m = g == i; f = np.where(m, F_, np.nan); rows.append({'批': i, '過去50日殘差%': np.nanmean(np.where(m, own[dd], np.nan)) * 100, '超額': fm(ci(xs[i - 1])), '前｜後': f'{np.nanmean(xs[i-1][Y<=2015]):+.2f}｜{np.nanmean(xs[i-1][Y>2015]):+.2f}', '原始報酬': np.nanmean(np.nanmean(f, 1)), '中位(每檔)': np.nanmedian(f), '贏股池比例': np.nanmean(np.where(m & np.isfinite(X_), X_ > 0, np.nan)) * 100, '大虧%': np.nanmean(np.where(m & np.isfinite(F_), F_ - .77 <= cut, np.nan)) * 100, '大賺%': np.nanmean(np.where(m & np.isfinite(F_), F_ >= (30 if h == 50 else 20), np.nan)) * 100})
        df = xs[4] - xs[0]; off = [np.nanmean(df[kk == j]) for j in range(1, 19)]; z = ci(df); p1, p2 = np.nanmean(df[Y <= 2015]), np.nanmean(df[Y > 2015]); sg = np.sign(z[0]); ok_ = z[1] * z[2] > 0 and p1 * p2 > 0 and sum(np.sign(off) == sg) >= 16
        print(f'\n## {nm}｜未來 {h} 日（大虧＝≤{cut}%）'); print(pd.DataFrame(rows).round(1).to_string(index=False)); print(f'5−1：{fm(z)} 兩期 {p1:+.2f}｜{p2:+.2f} 起點 {min(off):+.2f}～{max(off):+.2f}（同向 {sum(np.sign(off)==sg)}/18）→ {"有效" if ok_ else "未達標準"}；第5批−股池 {fm(ci(xs[4]))}')
        g10, x10 = series(10); print('十等分超額', [round(float(np.nanmean(v)), 2) for v in x10])
# 抽查
t = lo + 1500; j = int(np.nonzero(base[t])[0][100]); w = slice(t - 249, t + 1); k = ok[w, j]; Z = np.column_stack([np.ones(k.sum()), m1[w][k], m2[w][k]]); be = np.linalg.lstsq(Z, r[w, j][k], rcond=None)[0]; w2 = slice(t - 49, t + 1); k2 = ok[w2, j]; print('\n抽查', sid[j], str(dt[t])[:10], round(float((r[w2, j] - be[1] * m1[w2] - be[2] * m2[w2])[k2].sum()), 5), round(float(own[t, j]), 5))
