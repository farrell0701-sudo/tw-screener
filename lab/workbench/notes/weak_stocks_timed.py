# 觀察 O-221：空弱股（SP 反面）只在兩個時期做——大盤過熱後出現黑 K，或大盤在 200 日線下（使用者 2026-12-31 提出並確認：「只在這兩個時期做空，擇一」＝任一成立就空）
# 【執行前覆盤，寫於看任何擇時結果之前】
#   舊紀錄：O-194 過熱＋波動率溢價高時空台指期 → 否決（只看過熱 ΔCalmar −0.09；13 段深回撤有 9 段不是從過熱開始）；M-463 200 日線多空的空單那一半，確認段虧；L-189B 多空點空台指期保留集不過；M-286 過熱日 88% 之後 10 日沒有開始回撤
#   反駁：①單獨空的虧損主要來自多頭年（O-220：2009 −48%、2023 −28%），但 2009 春天的反彈正好在 200 日線下 → 200 日線會空在最猛的反彈裡 ②過熱黑 K 會一直出現在大多頭（2017、2020 下半、2021、2024）
#         ③支持的理由：弱股在大盤跌的月 +5.3%、漲的月 −3.8%，若兩時期的大盤平均報酬較低，省下的成本就多
#   新的地方：以前擇時都用在台指期或大盤，沒用在「長期不漲的弱股」；使用者指定，算重開理由
# 定義（寫死）
#   大盤 T_ld＝(EMA12 − EMA200) ÷ ATR20（加權指數；ATR 下限收盤 0.5%，同 wb.tld）；「95%」＝過去 750 個交易日的第 95 百分位（至少 500 日，不用未來）
#   過熱黑 K＝當天 T_ld ≥95 百分位且收盤 < 開盤；隔日開盤放空，最後一次訊號後維持 20 個交易日（使用者沒給出場；沿用 O-194 的 20 日）
#   200 日線下＝收盤 < 200 日均線；隔日開盤放空、站回後隔日開盤回補
#   兩者任一成立＝空；空的是當時有效的 SP 反面名單（成交額前 1/3；每月名單日 +1 開盤換）；2013～2014 訊號排除（同 O-220）
#   成本每邊 0.15%，進、出、換月都收
# 帳戶：O-220 更正後的做法——期貨帳戶每年初調回總資金 1/6、名目上限 3 倍權益、維持率 20% 視為追繳；主看名目 0.5 倍（有擇時、平均曝險低），並列 0.2 倍
# 標準「擇時有加分」（主：0.5 倍；全過才算）：
#   ①夏普 ≥「一直空、平均曝險相同」+0.05 ②夏普贏過 ≥95% 的時期整段平移（1,000 次）③最大回撤比放現金淺 ≥3 點 ④2007–15、2016–24 夏普都不低於放現金 −0.05 ⑤追繳 0 日
# 鄰居（檢查穩定，不挑最好）：百分位 90／97.5、維持 10／40 日、均線 150／250；另列把「95%平均值」讀成「平均值的 0.95 倍」
# 事前預期：全過 15%；②單獨過 35%；單獨空的年化由 −5.7% 變成 −3%～+3%、回撤變淺但仍 >40%
from pathlib import Path
SRC = Path(__file__).with_name('weak_stocks_short_c.py').read_text(encoding='utf-8'); exec(SRC[:SRC.index('W3, W2 = ')]); import glob
rng = np.random.default_rng(221); W2 = Q.G3 & (Q.am > 2 / 3)
ix = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(TT_ + 'TaiwanStockPrice_index/all.parquet'))]); ix = ix[ix.stock_id == 'TAIEX'].assign(date=lambda z: pd.to_datetime(z.date)).set_index('date').sort_index()[:'2024-11-22']; c, o_, h, l = (ix[k].astype(float) for k in ('close', 'open', 'max', 'min')); tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1); atr = tr.rolling(20).mean().clip(lower=c * .005); TM = (c.ewm(span=12, adjust=False).mean() - c.ewm(span=200, adjust=False).mean()) / atr; black = c < o_
def state(p=.95, hold=20, ma=200, mean=False):
    hot = (TM > .95 * TM.rolling(750, min_periods=500).mean()) if mean else (TM.rolling(750, min_periods=500).rank(pct=True) >= p); sig = hot & black; A = sig.astype(float).rolling(hold, min_periods=1).max() > 0; B = c < c.rolling(ma).mean(); f = lambda s: s.shift(1).reindex(days).fillna(False).astype(bool).to_numpy(); return f(A | B), f(A), f(B), sig
END = int(np.nonzero(days <= '2024-11-22')[0][-1]); st = ts[0] + 1
def legs(m):       # 當時有效名單的每日報酬：rc 收→收、ro 收→開、ri 開→收；nl＝換名單日；ok＝有名單
    rc, ro, ri, nl, ok = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T, bool), np.zeros(T, bool)
    for a, b in zip(ts, ts[1:] + [None]):
        b = min(b if b is not None and b - a < 30 else a + 21, END - 1); j = Q.j[(Q.t == a) & m].to_numpy(); j = j[C_[a + 1, j] > 0]
        if len(j) < 3: continue
        P = pd.DataFrame(np.vstack([OA_[a + 1, j], C_[a + 1:b + 1, j], OA_[b + 1, j]])).ffill().to_numpy(); u = P / P[0]; v = u.mean(1); s, e = a + 1, b + 1; O = pd.DataFrame(np.vstack([OA_[s:e, j]])).fillna(pd.DataFrame(P[1:-1])).to_numpy() / P[0]; vo = O.mean(1)
        ri[s:e] = v[1:-1] / vo - 1; ro[s + 1:e] = vo[1:] / v[1:-2] - 1; rc[s + 1:e] = v[2:-1] / v[1:-2] - 1; ro[e] = v[-1] / v[-2] - 1; nl[s] = True; ok[s:e] = True
    return rc, ro, ri, nl, ok
main = xs.reindex(days).fillna(0).to_numpy()
def acct(S, L, w=.5, c_=.0015, solo=False, refill=True):   # solo：只有空單帳戶（名目 w×權益，進場或換名單日重設）
    rc, ro, ri, nl, ok = L; S = S & ok; M, e, n = (0., 1., 0.) if solo else (5 / 6, 1 / 6, 0.); tot = []; mc = 0; yy = None; ex = []; y = days.year.to_numpy()
    for d in range(st, END + 1):
        new = S[d] and (n == 0 or nl[d])
        if n > 0 and (not S[d] or nl[d]): e -= n * ro[d] + n * (1 + ro[d]) * c_; n = 0.
        elif n > 0: e -= n * rc[d]; n *= 1 + rc[d]
        if not solo and refill and y[d] != yy: s = M + e; M, e = s * 5 / 6, s / 6; yy = y[d]
        if new: n = w * e if solo else min(w * M, 3 * max(e, 0)); e -= n * c_ + n * ri[d]; n *= 1 + ri[d]
        M *= 1 + main[d]; tot.append(M + e); mc += (not solo) and n > 0 and e < .2 * n; ex.append(n / (e if solo else M) if n > 0 else 0)
    t = np.array(tot); return np.diff(np.r_[1., t]) / np.r_[1., t[:-1]], mc, np.mean(ex)
Y = days[st:END + 1].year.to_numpy(); F = lambda r: f'{sh(r):.2f}（{sh(r[Y <= 2015]):.2f}／{sh(r[Y > 2015]):.2f}）／{md(r):.1f}%／{an(r):+.1f}%'; ALL = np.ones(T, bool); NO = np.zeros(T, bool)
S, A, B, sig = state(); L = legs(W2); g = (np.arange(T) >= st) & (np.arange(T) <= END)
sg = sig.reindex(days).fillna(False).to_numpy(bool) & g; print(f'① 過熱黑 K {sg.sum()} 天（合併 {int(((A & g)[1:] & ~(A & g)[:-1]).sum())} 段）、200 日線下占 {B[g].mean():.0%}、過熱後 20 日占 {A[g].mean():.0%}、兩者同時 {(A & B)[g].mean():.0%}（訊號當天就在 200 日線下 {(sg & (c < c.rolling(200).mean()).reindex(days).fillna(False).to_numpy(bool)).sum()} 天）；做空時間合計 {S[g].mean():.0%}')
r0, *_ = acct(NO, L); print('② 核對引擎（一直空，應接近 O-220：0.2 倍 2.08／−17.1、0.5 倍 2.18／−15.5；放現金 1.76／−19.8）：放現金', F(r0), '｜', '｜'.join(f'{w} 倍 {F(acct(ALL, L, w)[0])}' for w in (.2, .5)))
print('\n③ 只空（名目 1 倍、扣成本、空手日算 0）｜夏普／回撤／年化')
for nm, s_, m in (('一直空', ALL, W2), ('★兩個時期才空', S, W2), ('★同上，SP 反面全部', S, Q.G3), ('★同上，有股票期貨 ≥50 口', S, Q.G3 & Q.fut), ('同上，股池平均', S, Q.al)):
    l_ = L if m is W2 else legs(m); r, *_ = acct(s_, l_, 1., solo=True); print(f'  {nm}：{F(r)}')
rI = np.zeros(T); r_mk = mkd.copy(); Lx = (r_mk, np.zeros(T), r_mk, L[3], L[4]); r, *_ = acct(S, Lx, 1., .0002, solo=True); print(f'  對照 兩個時期空大盤（收盤口徑，每邊 0.02%）：{F(r)}')
r1, *_ = acct(S, L, 1., solo=True); print('  分年：' + '、'.join(f'{y}:{(np.prod(1 + r1[Y == y]) - 1) * 100:+.0f}' for y in np.unique(Y)))
q = pd.DataFrame(dict(m=mkd, r=L[0]))[g & L[4]]; s1 = S[g & L[4]]; print(f'  做空時期 vs 空手時期，每日平均×244：弱股 {q.r[s1].mean() * 24400:+.0f}% vs {q.r[~s1].mean() * 24400:+.0f}%；大盤 {q.m[s1].mean() * 24400:+.0f}% vs {q.m[~s1].mean() * 24400:+.0f}%')
print('\n④ 搭配 X1＋SP（每年初調回 20%）｜夏普（07–15／16–24）／回撤／年化｜追繳日｜平均曝險'); res = {}
for w in (.5, .2):
    r, mc, ex = acct(S, L, w); r_a, mc_a, ex_a = acct(ALL, L, w); w_ = w * ex / ex_a; r_e, mc_e, ex_e = acct(ALL, L, w_); res[w] = (r, mc, r_e); print(f'  ★兩個時期 {w} 倍：{F(r)}｜{mc}｜{ex:.2f}\n   一直空 {w} 倍：{F(r_a)}｜{mc_a}｜{ex_a:.2f}\n   一直空、平均曝險相同（{w_:.2f} 倍）：{F(r_e)}｜{mc_e}｜{ex_e:.2f}')
print('   放現金：', F(r0)); N = END - st + 1; sS = S[st:END + 1]; Z = []
for k in rng.integers(60, N - 60, 1000): s_ = NO.copy(); s_[st:END + 1] = np.roll(sS, k); r, *_ = acct(s_, L); Z.append((sh(r), md(r)))
Z = np.array(Z); r, mc, r_e = res[.5]; p = (Z[:, 0] < sh(r)).mean(); print(f'⑤ 時期平移 1,000 次：夏普 中位 {np.median(Z[:, 0]):.2f}（5～95% {np.percentile(Z[:, 0], 5):.2f}～{np.percentile(Z[:, 0], 95):.2f}），本規則第 {p:.0%}；回撤 中位 {np.median(Z[:, 1]):.1f}%，本規則贏過 {(Z[:, 1] < md(r)).mean():.0%}')
J = [sh(r) >= sh(r_e) + .05, p >= .95, md(r) >= md(r0) + 3, all(sh(r[k]) >= sh(r0[k]) - .05 for k in (Y <= 2015, Y > 2015)), mc == 0]; print('標準 ①～⑤：', ''.join('✓' if x else '✗' for x in J))
print('\n⑥ 鄰居（0.5 倍搭配｜只空 1 倍）')
for nm, kw in (('主', {}), ('90 百分位', dict(p=.9)), ('97.5 百分位', dict(p=.975)), ('維持 10 日', dict(hold=10)), ('維持 40 日', dict(hold=40)), ('均線 150', dict(ma=150)), ('均線 250', dict(ma=250)), ('「平均值的 0.95 倍」讀法', dict(mean=True))): s_ = state(**kw)[0]; r, mc, ex = acct(s_, L); u, *_ = acct(s_, L, 1., solo=True); print(f'  {nm}（做空 {s_[g].mean():.0%}）：{F(r)}｜追繳 {mc}｜只空 {md(u):.1f}%／{an(u):+.1f}%')
print('\n⑦ 附（不分開判定，只供解釋）：只過熱黑 K', F(acct(A & ~B, L)[0]), '｜只 200 日線下', F(acct(B, L)[0])); e0 = np.cumprod(1 + main[st:END + 1]); pk = np.maximum.accumulate(e0); dd_ = e0 / pk - 1; seg = []; i = 0
while i < N:
    if dd_[i] < 0:
        k = i
        while k < N and dd_[k] < 0: k += 1
        if dd_[i:k].min() <= -.12: b = i + int(dd_[i:k].argmin()); seg.append((i, b, dd_[b]))
        i = k
    else: i += 1
for a, b, v in seg: s_ = slice(a, b + 1); print(f'  X1＋SP 回撤 {str(days[st + a])[:10]}～{str(days[st + b])[:10]} {v * 100:.0f}%：這段做空時間 {sS[s_].mean():.0%}，空單（1 倍）{(np.prod(1 + r1[s_]) - 1) * 100:+.0f}%')
