"""O-212：開盤 30 分突破（O-201 唯一超過運氣範圍的小優勢）——只在「波動大」的日子做，夠不夠付成本
【執行前覆盤，寫於看結果之前】
緣由：使用者 2026-12-29 要求繼續找；新想法＝不找單一夏普 1.5，而是找幾個小而互不相關的優勢合起來（√Σ夏普²：5 個 0.7 → 1.57）。最後合併後仍須過使用者三條標準，標準沒有放寬。
查舊：O-201 前 30 分突破＋停損（同資料）1,417 次、毛 +0.052%（t 3.5）、毛夏普 1.44、淨 0.14（當時成本 0.047%）、現在成本 0.88、相關 −0.10；當時寫下「波動大時才做」可再試最多 6 格。O-209 觀察：區間越大越好（前 15 分版）。
機制：成本是固定點數，波動大時走得遠；避險盤在波動大時追漲殺跌（尾盤順勢文獻的同一原因）。
反證：波動大的日子每筆晃動也大 → 每筆變大不代表夏普變好；日子變少會讓年夏普下降。
進出場（完全同 O-201）：08:45～09:14 高低點；之後第一次 1 分收盤突破 → 下一分鐘開盤順勢進；停損＝區間另一端；13:44 出；每天一次。
濾網（全部 09:15 以前已知，門檻一律用「自己過去的中位數」，不另選數字）共 6 格，事前列完：
 F1 開盤 30 分振幅 ≥ 過去 60 日中位；F2 前 5 日日盤平均振幅 ≥ 過去 250 日中位；F3 |跳空| ≥ 過去 60 日中位；F4 前一日選擇權隱含波動 ≥ 過去 250 日中位；F5 F1 且 F2；F6 四個裡至少兩個。
資料：TX 日盤 1 分 K 2011～2016（探索）；為了公平，全部只算 2012 年起（前 250 日當暖身）。2017 年起不讀。
對照：①不濾 ②沒過濾網的日子 ③隨機挑同樣多天 5,000 次 ④濾網整段平移 2,000 次取 6 格最大 → 挑最好一格的運氣。
「零件」標準（事前固定；當零件用，不是獨立策略）：毛 t ≥3；當時成本淨夏普 ≥0.5；前後半淨皆正；勝過 95% 隨機挑日；與 X1＋SP 相關 <0.40；X1＋SP 最差 10% 週淨 ≥0。使用者三條照樣報告。
事前預期：每筆毛由 0.05% 升到 0.07～0.08%；當時成本淨夏普 0.3～0.6；至少一格過零件標準 25%。"""
import io, contextlib; s_ = open('txf_orb15_pullback.py', encoding='utf-8').read().split("if __name__ == '__main__':")[0]; exec(s_)
IV = pd.read_pickle(LAB / 'cache/opt_iv.pkl'); iv = IV['atm'].copy(); iv.index = pd.to_datetime(iv.index); ivp = pd.Series(iv.reindex(iv.index.union(days)).ffill().shift(1).reindex(days).to_numpy(float))
sg, _ = signals(n0=30, bar=1, pull=False); T = run(sg, None); print('核對 O-201：次 %d（1417）、毛 %.3f%%（0.052）' % (len(T), T.g.mean() * 100))
S = lambda v: pd.Series(np.asarray(v, float)); OR = S((H[:, :30].max(1) / L[:, :30].min(1) - 1) * 100); RG = S((H.max(1) / L.min(1) - 1) * 100); GP = S(np.abs(O[:, 0] / PC - 1) * 100); med = lambda x, k: x.rolling(k, min_periods=int(k * .8)).median().shift(1); r5 = RG.rolling(5).mean().shift(1)
F1, F2, F3, F4 = (OR >= med(OR, 60)), (r5 >= med(r5, 250)), (GP >= med(GP, 60)), (ivp >= med(ivp, 250)); FF = {'F1 開盤振幅大': F1, 'F2 近5日振幅大': F2, 'F3 跳空大': F3, 'F4 隱含波動高': F4, 'F5 F1且F2': F1 & F2, 'F6 四取二': (F1.astype(int) + F2 + F3 + F4) >= 2}; FF = {k: v.to_numpy(bool) for k, v in FF.items()}
W0 = np.asarray(days >= '2012-01-15'); T = T[W0[T.d]].reset_index(drop=True); nd = W0.sum(); hf2 = np.asarray(days < '2014-07-01'); Bx, wx = B[W0], wk[W0]; w = lambda v: pd.Series(np.log1p(v)).groupby(wx).sum(); bw = w(Bx); worst = bw <= bw.quantile(.1); cnow = 3.6 / 22000 + 4e-5; c40 = 3.6 / 40000 + 4e-5; rng = np.random.default_rng(212); net = (T.g - T.c).to_numpy()
def row(nm, m):
    q = T[m]; day = lambda v: np.bincount(q.d, v, n)[W0]; G, N_ = day(q.g.to_numpy()), day((q.g - q.c).to_numpy()); rs = np.array([net[rng.choice(len(T), len(q), replace=False)].mean() for _ in range(5000)]) if len(q) < len(T) else None; a = hf2[q.d]; Nq = (q.g - q.c).to_numpy()
    return dict(格=nm, 次=len(q), 占=len(q) / len(T) * 100, 勝率淨=(Nq > 0).mean() * 100, 每筆毛=q.g.mean() * 100, 毛t=q.g.mean() / q.g.std() * len(q) ** .5, 每筆淨=Nq.mean() * 100, 勝隨機挑日=(rs < Nq.mean()).mean() * 100 if rs is not None else np.nan, 毛夏普=sh(G), 淨夏普=sh(N_), 成本22000=sh(day((q.g - cnow).to_numpy())), 成本40000=sh(day((q.g - c40).to_numpy())), 前半淨=Nq[a].mean() * 100, 後半淨=Nq[~a].mean() * 100, 年化淨=(eq(N_)[-1] ** (246 / nd) - 1) * 100, 回撤=mdd(N_) * 100, 偏態=skew(Nq), 相關=np.corrcoef(N_, Bx)[0, 1], 最差週=np.expm1(w(N_)[worst]).mean() * 100)
rows = [row('不濾', np.ones(len(T), bool))]; [rows.extend((row(k, f[T.d]), row('  （沒過）', ~f[T.d]))) for k, f in FF.items()]; R = pd.DataFrame(rows); print('期間', days[W0][0].date(), days[W0][-1].date(), nd, '日'); print(R.round(3).to_string(index=False)); g0 = np.zeros(n); g0[T.d] = net; tr = np.zeros(n, bool); tr[T.d] = True; ix = np.nonzero(W0)[0]; FM = np.stack([f[ix] for f in FF.values()]); gx, tx = g0[ix], tr[ix]; zz = lambda M: np.array([sh(np.where(m & tx, gx, 0)) for m in M]); re_ = zz(FM); mx = np.array([zz(np.roll(FM, int(j), 1)).max() for j in rng.integers(20, len(ix) - 20, 2000)]); print('6 格最好淨夏普 %.2f；濾網平移後 6 格最大 中位 %.2f、95%% %.2f；p %.3f' % (re_.max(), np.median(mx), np.quantile(mx, .95), (mx >= re_.max()).mean()))
z = R[~R.格.str.startswith(' ')].iloc[1:]; ok = (z.毛t >= 3) & (z.淨夏普 >= .5) & (z.前半淨 > 0) & (z.後半淨 > 0) & (z.勝隨機挑日 >= 95) & (z.相關 < .4) & (z.最差週 >= 0); print('過零件標準：', list(z.格[ok]) or '無'); y = np.asarray(days.year); print('分年淨%（不濾｜各濾網）', {int(k): [round(float(net[y[T.d] == k].sum() * 100), 1)] + [round(float(net[(y[T.d] == k) & f[T.d]].sum() * 100), 1) for f in FF.values()] for k in np.unique(y[T.d])}); print('濾網彼此重疊（相關）'); print(pd.DataFrame({k[:2]: f[ix] for k, f in FF.items()}).astype(float).corr().round(2).to_string())
