"""O-210：使用者的 MultiCharts 程式「多空點＋RSI(2) 短波段（C 版）」——照程式重做，拆開三種進場（只看 2007～2015 探索段）
【執行前覆盤，寫於看結果之前】
查舊：使用者 2026-12-06 在 Blave 跑過 C 版：年化 +1.9%、MCPT p 0.227（非登記，算 1 個變體；當時已看過到 2024-11 的整體數字 → 2016 以後對這條規則不是全新）。M-463：多空點多空在確認段不勝隨機，空單虧。RSI(2) 只做多草案 2026-12-23 決定不做；這次是使用者重新提出、請我評估。M-474／O-200：台指期 5 日略反轉（相關 −0.08～−0.11）、1～3 日約 0。
資料：tw-data v1.1.1 TaiwanFuturesDaily TX 日盤，近月（到期日在當天之後），換月用同合約報酬連續調整；**只讀到 2015-12-31**。2007～2015 沒有夜盤，所以「期貨日線含夜盤」的差別在這段看不到。
規則：逐行照 PowerLanguage 程式（狀態機、收盤判斷、隔天開盤成交、2×ATR(20) 收盤停損、多 10 根／空 5 根時間出場、停損後要等狀態歸零才再進）。RSI 用 Wilder 平滑、ATR 用簡單平均（MultiCharts 內建函數的算法）。1 倍、固定不加碼。
成本：來回 3.6 點＋期交稅十萬分之四。
拆解：上漲區回檔做多（RSI<10）、下跌區搶反彈做多（RSI<5）、下跌區反彈做空（RSI>90 且收盤 <200 日線）。
檢查（事前列完 5 個，不挑）：RSI 門檻全部放寬（15／10／85）、收緊（5／2／95）、出場均線 3、10、不設停損。
對照：①一直做多 ②同樣筆數、同方向、同抱法天數，隨機日期進場 2,000 次。
標準（使用者短週期標準）：淨夏普 >1.5、與 X1＋SP 相關 <0.40、X1＋SP 最差 10% 週平均 >0。
事前預期：勝率 60%～70%、賺小賠大；淨夏普 0～0.5；空單賠；X1＋SP 大跌週跟著賠；三條全過 2%。"""
import glob, numpy as np, pandas as pd; from pathlib import Path; from scipy.stats import skew
LAB = Path(__file__).resolve().parents[2]; D_ = Path('/home/claude/tw-data-v1.1.1/staged'); END_ = pd.Timestamp('2015-12-31')
f = pd.concat([pd.read_parquet(p) for y in range(2005, 2016) for p in glob.glob(str(D_ / f'TaiwanFuturesDaily/**/{y}.parquet'), recursive=True)]); f = f[(f.futures_id == 'TX') & (f.trading_session == 'position') & f.contract_date.str.fullmatch(r'\d{6}')].copy(); f['date'] = pd.to_datetime(f.date); assert f.date.max() <= END_
h_, l_ = ('max', 'min') if 'max' in f else ('high', 'low'); f = f[f.close > 0]; s = pd.read_parquet(D_ / 'TaiwanFuturesFinalSettlementPrice/all.parquet'); s = s[(s.futures_id == 'TX') & s.contract_month.astype(str).str.fullmatch(r'\d{6}')]; EX = {str(m): pd.Timestamp(str(d)[:10]) for m, d in zip(s.contract_month, s.date)}; f['exp'] = f.contract_date.map(EX); f = f[f.exp.notna()]
days = pd.DatetimeIndex(sorted(f.date.unique())); hd = f[f.exp > f.date].groupby('date').exp.min(); g = f[f.exp == f.date.map(hd)].drop_duplicates('date').set_index('date').sort_index(); cl = f.set_index(['date', 'contract_date']).close; F = [1.]
for a, b in zip(g.index[:-1], g.index[1:]): F.append(F[-1] * (cl[(a, g.contract_date[a])] / cl[(a, g.contract_date[b])] if g.contract_date[a] != g.contract_date[b] else 1.))
F = np.array(F); O, H, L, C = (g[k].to_numpy(float) * F for k in ('open', h_, l_, 'close')); raw = g.close.to_numpy(float); D = g.index; n = len(D); roll = np.r_[False, g.contract_date.to_numpy()[1:] != g.contract_date.to_numpy()[:-1]]
assert (O > 0).all() and (H >= L).all()
def rsi(c, k):
    d = np.diff(c, prepend=c[0]); u, v = np.maximum(d, 0), np.maximum(-d, 0); a = b = 0.; r = np.full(len(c), 50.)
    for t in range(1, len(c)):
        a, b = ((u[1:k + 1].mean(), v[1:k + 1].mean()) if t == k else ((a * (k - 1) + u[t]) / k, (b * (k - 1) + v[t]) / k) if t > k else (0., 0.)); r[t] = 100 * a / (a + b) if a + b > 0 else 50.
    return r
R2 = rsi(C, 2); TR = np.maximum(H, np.r_[C[0], C[:-1]]) - np.minimum(L, np.r_[C[0], C[:-1]]); ATR = pd.Series(TR).rolling(20).mean().to_numpy(); M200 = pd.Series(C).rolling(200).mean().to_numpy(); mo = D.month.to_numpy(); PV = np.full(n, np.nan); ch, cw, ph, pw = H[0], L[0], np.nan, np.nan
for t in range(1, n):
    if mo[t] != mo[t - 1]: ph, pw, ch, cw = ch, cw, H[t], L[t]
    else: ch, cw = max(ch, H[t]), min(cw, L[t])
    PV[t] = (max(ch, ph) + min(cw, pw)) / 2 if ph == ph else np.nan
i0 = int(D.searchsorted(pd.Timestamp('2007-01-01'))); cost = 1.8 / raw + 2e-5
def sim(lu=10, ld=5, sh_=90, me=5, stop=True, legs=(1, 2, 3)):
    M5 = pd.Series(C).rolling(me).mean().to_numpy(); pnl = np.zeros(n); base = 0; pos = 0; T = []; e = None; order = None; leg = 0
    for t in range(200, n):
        # 開盤成交
        if order is not None:
            k, val = order; order = None
            if k == 'exit': pnl[t] += pos * (O[t] / C[t - 1] - 1) - cost[t]; T.append((e[0], t, pos, pos * (O[t] / e[1] - 1) - cost[e[0]] - cost[t], e[3], val)); hold = 0; pos = 0
            else: pos, dist, lg = val; e = (t, O[t], dist, lg); pnl[t] += pos * (C[t] / O[t] - 1) - cost[t]
        elif pos: pnl[t] += pos * (C[t] / C[t - 1] - 1)
        if pos and roll[t] and e[0] != t: pnl[t] -= 2 * cost[t]
        # 收盤判斷
        up = C[t] >= PV[t]; prev = base; ex = False; lg = 0
        if base == 1 and (R2[t] > 70 or C[t] > M5[t]) or base == -1 and (R2[t] < 30 or C[t] < M5[t] or up): base = 0; ex = True
        if base == 0 and not ex:
            if up and R2[t] < lu: base, lg = 1, 1
            elif not up and R2[t] < ld: base, lg = 1, 2
            elif not up and R2[t] > sh_ and C[t] < M200[t]: base, lg = -1, 3
        if t == n - 1: break
        if pos:
            if base != pos: order = ('exit', '訊號')
            elif stop and pos * (C[t] - e[1]) <= -e[2]: order = ('exit', '停損')
            elif t - e[0] >= (10 if pos > 0 else 5) - 1: order = ('exit', '時間')
        elif prev == 0 and base != 0 and t >= i0 - 1 and lg in legs: order = ('in', (base, 2 * ATR[t], lg))
    return pnl[i0:], T
DD = D[i0:]; y = np.asarray(DD.year); B = pd.read_pickle(LAB / 'cache/x1sp_daily.pkl')['組合'].reindex(DD).fillna(0).to_numpy(); wk = pd.Series(DD).dt.to_period('W').astype(str).to_numpy(); w = lambda v: pd.Series(np.log1p(v)).groupby(wk).sum(); bw = w(B); worst = bw <= bw.quantile(.1); sh = lambda v: v.mean() / v.std() * 246 ** .5; eq = lambda v: np.cumprod(1 + v); mdd = lambda v: (eq(v) / np.maximum.accumulate(np.r_[1, eq(v)])[1:] - 1).min(); ann = lambda v: eq(v)[-1] ** (246 / len(v)) - 1; al = C[i0:] / C[i0 - 1:-1] - 1
def row(nm, v, T): r = np.array([z[3] for z in T]) * 100; hd_ = [z[1] - z[0] for z in T]; return dict(版本=nm, 筆=len(r), 勝率=(r > 0).mean() * 100, 每筆淨=r.mean(), 賺均=r[r > 0].mean(), 賠均=r[r <= 0].mean(), 最慘=r.min(), 平均抱=np.mean(hd_), 停損占=np.mean([z[5] == '停損' for z in T]) * 100, 年化=ann(v) * 100, 夏普=sh(v), 回撤=mdd(v) * 100, 偏態=skew(r), 在場=(np.abs(v) > 0).mean() * 100, 相關=np.corrcoef(v, B)[0, 1], 最差週=np.expm1(w(v)[worst]).mean() * 100, 前半=sh(v[y <= 2011]), 後半=sh(v[y > 2011]))
main = sim(); rows = [row('照程式', *main)] + [row(k, *sim(legs=(l,))) for k, l in (('只留 上漲區回檔做多', 1), ('只留 下跌區搶反彈做多', 2), ('只留 下跌區反彈做空', 3))] + [row(k, *sim(**q)) for k, q in (('門檻放寬 15/10/85', dict(lu=15, ld=10, sh_=85)), ('門檻收緊 5/2/95', dict(lu=5, ld=2, sh_=95)), ('出場均線 3', dict(me=3)), ('出場均線 10', dict(me=10)), ('不設停損', dict(stop=False)))]
pd.set_option('display.width', 260); pd.set_option('display.unicode.east_asian_width', True); print('日數', len(DD), DD[0].date(), DD[-1].date(), '成本來回中位 %.3f%%' % (np.median(cost[i0:]) * 200)); print(pd.DataFrame(rows).round(2).to_string(index=False)); print(f'一直做多：年化 {ann(al):.1%} 夏普 {sh(al):.2f} 回撤 {mdd(al):.1%} 相關 {np.corrcoef(al, B)[0, 1]:.2f}')
v, T = main; print('分年淨%', {int(k): round(float((np.prod(1 + v[y == k]) - 1) * 100), 1) for k in np.unique(y)}); rng = np.random.default_rng(210); Q = [[] for _ in range(4)]
for _ in range(2000):
    z = []
    for a, b, s_, r, lg, _w in T: h = b - a; k = int(rng.integers(i0, n - h - 1)); z.append((lg, s_ * (O[k + h] / O[k] - 1) - cost[k] - cost[k + h]))
    z = np.array(z); Q[0].append(z[:, 1].mean()); [Q[l].append(z[z[:, 0] == l, 1].mean()) for l in (1, 2, 3)]
for l, nm in ((0, '全部'), (1, '上漲區回檔做多'), (2, '下跌區搶反彈'), (3, '下跌區做空')): r = np.mean([z[3] for z in T if l in (0, z[4])]); q = np.array(Q[l]); print(f'對隨機日期：{nm} {sum(l in (0, z[4]) for z in T)} 筆 每筆 {r * 100:+.2f}%、隨機 {q.mean() * 100:+.2f}%、勝過 {(q < r).mean():.0%}')
print('最慘 5 筆', [(D[z[0]].date().isoformat(), '多' if z[2] > 0 else '空', z[5], f'{z[3] * 100:.1f}%') for z in sorted(T, key=lambda z: z[3])[:5]]); wv = w(v); print('X1＋SP 最差 6 週：', [(k[:10], f'{np.expm1(bw[k]) * 100:.1f}', f'{np.expm1(wv[k]) * 100:+.1f}') for k in bw.nsmallest(6).index]); print('疊加 0.5 倍：X1＋SP 夏普 %.2f→%.2f 回撤 %.1f→%.1f%%' % (sh(B), sh(B + .5 * v), mdd(B) * 100, mdd(B + .5 * v) * 100))
z = T[10]; a = z[0]; print('抽查', D[a - 1].date(), '收', raw[a - 1], 'RSI2 %.1f' % R2[a - 1], '多空點 %.0f' % (PV[a - 1] / F[a - 1]), '→', D[a].date(), '開', g.open.iloc[a], '多' if z[2] > 0 else '空', '出', D[z[1]].date(), g.open.iloc[z[1]], z[5], f'{z[3] * 100:+.2f}%', 'PnL 核對', round(sum(q[3] for q in T) * 100, 1), round(v.sum() * 100, 1))
