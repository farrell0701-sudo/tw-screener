"""O-211：多空點＋RSI 短波段搬到小時 K（使用者 2026-12-29：當初不能用小時週期，現在可以，參數預計要改）
【執行前覆盤，寫於看結果之前】
查舊：O-210（日線版 2007～2015 淨夏普 0.11，只有「之上回檔做多」較好）；O-202（小時 K 60MA 順勢 淨夏普 +0.48 → 約 3 天尺度偏向延續，不利反轉）；O-204（小時反做 停利0.5/停損1.0 勝率 71%、淨夏普 0.33）；O-200（1～3 日約 0、5 日略反轉）。
為什麼參數一定要改：①RSI(2)、5 根均線在小時 K 只有幾小時，每筆賺賠變小、成本不變 ②直接換算成同樣時間（×19）就等於日線版，沒有新東西。所以有意義的是「中間速度」。
做法（避免挑參數）：只有一個自由度＝放慢倍數 k，其餘照原程式比例連動：RSI 長度 2k、出場均線 5k、時間出場 多 10k／空 5k 根、趨勢均線 200k、停損 2×ATR(20 根)×√k（波動隨時間開根號放大）。
  RSI 變長後不會到 10 以下 → 門檻改成「出現頻率和 RSI(2) 的 10／5／90／70／30 相同」的值（只看 RSI 分布，不看報酬）。
  k＝1（原封不動）、2、4、8、19（約等於日線版）；多空點 ＝ 月（原程式：上月＋本月高低中點）、週（上週＋本週）→ 共 10 格，事前列完。
資料：TX 全日盤小時 K（一天 19 根）**2017-05-15～2020-12-31（探索）**；2021 年起不讀。重現：2011～2016 日盤小時 K（一天 5 根，同樣根數）只看方向。k＝19 的 200k 根均線資料不足 → 該格空單只在均線有值後才做。
執行：小時收盤判斷、下一根第一分鐘開盤成交；停損也是收盤判斷（同原程式）；1 倍；成本來回 3.6 點＋期交稅十萬分之四，跨換月多收一次來回。
對照：部位整段平移 2,000 次（10 格同一次用同一個平移）→ 每格勝過幾成、以及「10 格中最好的一格」純運氣能到多少。
標準（使用者）：淨夏普 >1.5、與 X1＋SP 相關 <0.40、X1＋SP 最差 10% 週平均 >0。提名另需：最好格超過 95% 的「運氣最大值」、前後半皆正、相鄰 k 同為正、2011～2016 同為正。
事前預期：k＝1 淨夏普 −1.5～−0.5（成本吃掉）；越慢越好但最好約 0.3～0.8；下跌區搶反彈在 2017～2020 比 2007～2015 好；提名機率 3%。"""
import numpy as np, pandas as pd; from scipy.stats import skew
from txf_snr_fresh import load, LAB
from txf_rsi_util import rsi
def prep(x):
    b = x['H']; O, H, L, C = b['O'], b['H'], b['L'], b['C']; td = pd.DatetimeIndex(x['td'][b['be']]); fr = x['f'][b['be']]; roll = np.r_[False, np.abs(np.diff(fr)) > 1e-12]; PV = {}
    for nm, key in (('月', td.year * 12 + td.month), ('週', td.to_period('W').astype('int64') if hasattr(td.to_period('W'), 'astype') else None)):
        key = np.asarray(key); v = np.full(len(C), np.nan); ch, cw, ph, pw = H[0], L[0], np.nan, np.nan
        for t in range(1, len(C)):
            if key[t] != key[t - 1]: ph, pw, ch, cw = ch, cw, H[t], L[t]
            else: ch, cw = max(ch, H[t]), min(cw, L[t])
            v[t] = (max(ch, ph) + min(cw, pw)) / 2 if ph == ph else np.nan
        PV[nm] = v
    TR = np.maximum(H, np.r_[C[0], C[:-1]]) - np.minimum(L, np.r_[C[0], C[:-1]]); return dict(O=O, H=H, L=L, C=C, td=td, roll=roll, PV=PV, ATR=pd.Series(TR).rolling(20).mean().to_numpy(), cost=1.8 / x['raw'][b['be']] + 2e-5, ts=x['ts'][b['bs']], f=fr, days=x['days'])
def sim(z, k, pv, start, legs=(1, 2, 3), r2=None):
    O, C, cost, roll = z['O'], z['C'], z['cost'], z['roll']; n = len(C); r2 = rsi(C, 2) if r2 is None else r2; R = rsi(C, 2 * k) if k > 1 else r2; q = [(r2 < a).mean() for a in (10, 5, 90, 70, 30)]; lu, ld, su, xl, xs = (10, 5, 90, 70, 30) if k == 1 else np.quantile(R, q); M = pd.Series(C).rolling(5 * k).mean().to_numpy(); MT = pd.Series(C).rolling(200 * k).mean().to_numpy(); PV = z['PV'][pv]; mult = 2 * k ** .5; G = np.zeros(n); K = np.zeros(n); P = np.zeros(n); base = pos = 0; order = e = None; T = []; s0 = int(np.argmax(z['td'] >= start))
    for t in range(max(40, 6 * k), n):
        if order is not None:
            kind, val = order; order = None
            if kind == 'x': G[t] += pos * (O[t] / C[t - 1] - 1); K[t] += cost[t]; T.append((e[0], t, pos, pos * (O[t] / e[1] - 1), cost[e[0]] + cost[t] + e[4], e[3], val)); pos = 0
            else: pos, dist, lg = val; e = [t, O[t], dist, lg, 0.]; G[t] += pos * (C[t] / O[t] - 1); K[t] += cost[t]
        elif pos: G[t] += pos * (C[t] / C[t - 1] - 1)
        if pos and roll[t] and e[0] != t: K[t] += 2 * cost[t]; e[4] += 2 * cost[t]
        P[t] = pos; up = C[t] >= PV[t]; prev = base; ex = False; lg = 0
        if base == 1 and (R[t] > xl or C[t] > M[t]) or base == -1 and (R[t] < xs or C[t] < M[t] or up): base = 0; ex = True
        if base == 0 and not ex and PV[t] == PV[t]:
            if up and R[t] < lu: base, lg = 1, 1
            elif not up and R[t] < ld: base, lg = 1, 2
            elif not up and R[t] > su and MT[t] == MT[t] and C[t] < MT[t]: base, lg = -1, 3
        if t >= n - 2: break
        if pos:
            if base != pos: order = ('x', '訊號')
            elif pos * (C[t] - e[1]) <= -e[2]: order = ('x', '停損')
            elif t - e[0] >= (10 if pos > 0 else 5) * k - 1: order = ('x', '時間')
        elif prev == 0 and base and t >= s0 - 1 and lg in legs: order = ('i', (base, mult * z['ATR'][t], lg))
    return G, K, P, T, (lu, ld, su)
sh = lambda v: v.mean() / v.std() * 246 ** .5 if v.std() > 0 else np.nan; eq = lambda v: np.cumprod(1 + v); mdd = lambda v: (eq(v) / np.maximum.accumulate(np.r_[1, eq(v)])[1:] - 1).min()
if __name__ == '__main__':
    pd.set_option('display.width', 270); pd.set_option('display.unicode.east_asian_width', True); KS = (1, 2, 4, 8, 19); X1 = prep(load(2017, 2020, '2017-05-15', '2020-12-31', ('day', 'night'))); X0 = prep(load(2011, 2016, '2011-01-01', '2016-12-31', ('day',)))
    st1, st0 = pd.Timestamp('2017-07-01'), pd.Timestamp('2011-03-01'); D = X1['days'][X1['days'] >= st1]; B = pd.read_pickle(LAB / 'cache/x1sp_daily.pkl')['組合'].reindex(D).fillna(0).to_numpy(); wk = pd.Series(D).dt.to_period('W').astype(str).to_numpy(); w = lambda v: pd.Series(np.log1p(v)).groupby(wk).sum(); bw = w(B); worst = bw <= bw.quantile(.1); dly = lambda z, v, d: pd.Series(v).groupby(np.asarray(z['td'])).sum().reindex(d).fillna(0).to_numpy(); D0 = X0['days'][X0['days'] >= st0]; hf = np.arange(len(D)) < len(D) // 2; cri = np.asarray((D >= '2020-02-01') & (D <= '2020-04-30'))
    rows = []; KP = {}; LG = []
    for pv in ('月', '週'):
        for k in KS:
            G, K, P, T, q = sim(X1, k, pv, st1); v = dly(X1, G - K, D); gv = dly(X1, G, D); r = np.array([z[3] - z[4] for z in T]) * 100; a = np.array([z[3] for z in T]) * 100; g0, k0, _, T0, _ = sim(X0, k, pv, st0); v0 = dly(X0, g0 - k0, D0); KP[pv, k] = (G, K, P, T, v)
            rows.append(dict(多空點=pv, k=k, RSI=f'{2 * k}根<{q[0]:.0f}/{q[1]:.0f}/>{q[2]:.0f}', 筆=len(r), 每年=len(r) / len(D) * 246, 勝率=(r > 0).mean() * 100, 每筆毛=a.mean(), 每筆淨=r.mean(), 賺均=r[r > 0].mean(), 賠均=r[r <= 0].mean(), 最慘=r.min(), 抱幾小時=np.median([z[1] - z[0] for z in T]), 毛夏普=sh(gv), 淨夏普=sh(v), 年化=(eq(v)[-1] ** (246 / len(v)) - 1) * 100, 回撤=mdd(v) * 100, 偏態=skew(r), 前半=sh(v[hf]), 後半=sh(v[~hf]), 去危機=sh(v[~cri]), 相關=np.corrcoef(v, B)[0, 1], 最差週=np.expm1(w(v)[worst]).mean() * 100, 重現毛=sh(dly(X0, g0, D0)), 重現淨=sh(v0)))
            LG.append(dict(多空點=pv, k=k, **{f'{n}{c}': f(np.array([(z[3] - z[4]) * 100 for z in T if z[5] == l])) for l, n in ((1, '上回檔多'), (2, '下搶反彈'), (3, '下做空')) for c, f in (('筆', len), ('勝率', lambda u: (u > 0).mean() * 100 if len(u) else np.nan), ('每筆淨', lambda u: u.mean() if len(u) else np.nan))}, **{f'重現{n}': np.mean([(z[3] - z[4]) * 100 for z in T0 if z[5] == l]) if any(z[5] == l for z in T0) else np.nan for l, n in ((1, '上多'), (2, '下多'), (3, '下空'))}))
    c = X1['C']; rr = np.r_[0, c[1:] / c[:-1] - 1]; s0 = int(np.argmax(X1['td'] >= st1)); rng = np.random.default_rng(211); Rr = rr[s0:]; PP = np.stack([KP[a, b][2][s0:] for a in ('月', '週') for b in KS]); zf = lambda Q: (lambda y: y.mean(1) / y.std(1))(Q * Rr); real = zf(PP); Sx = np.array([zf(np.roll(PP, int(j), 1)) for j in rng.integers(200, PP.shape[1] - 200, 2000)]); ann_ = (19 * 246) ** .5
    R = pd.DataFrame(rows); R['勝過平移'] = (Sx < real).mean(0) * 100; al = dly(X1, rr, D); print('探索', D[0].date(), D[-1].date(), len(D), '日；K 棒', len(c), '；成本來回中位 %.3f%%' % (np.median(X1['cost']) * 200)); print(R.round(2).to_string(index=False)); print('\n三種進場拆開（探索；右邊三欄＝2011～2016 日盤每筆淨%）'); print(pd.DataFrame(LG).round(2).to_string(index=False))
    print(f'\n一直做多 夏普 {sh(al):.2f} 回撤 {mdd(al):.1%} 相關 {np.corrcoef(al, B)[0, 1]:.2f}｜10 格最好的毛夏普 {real.max() * ann_:.2f}，運氣最大值 中位 {np.median(Sx.max(1)) * ann_:.2f}、95% {np.quantile(Sx.max(1), .95) * ann_:.2f}'); i = int(R.淨夏普.values.argmax()); pv, k = R.多空點[i], int(R.k[i]); v = KP[pv, k][4]; T = KP[pv, k][3]; print('淨夏普最高格', pv, k, '分年', {int(y): f'{(np.prod(1 + v[D.year == y]) - 1) * 100:+.1f}%' for y in range(2017, 2021)}, '出場', pd.Series([z[6] for z in T]).value_counts().to_dict(), '｜疊加 0.5 倍 夏普 %.2f→%.2f 回撤 %.1f→%.1f%%' % (sh(B), sh(B + .5 * v), mdd(B) * 100, mdd(B + .5 * v) * 100)); wv = w(v); print('  X1＋SP 最差 6 週', [(a[:10], f'{np.expm1(bw[a]) * 100:.1f}', f'{np.expm1(wv[a]) * 100:+.1f}') for a in bw.nsmallest(6).index])
    T = KP['月', 1][3]; z = T[len(T) // 2]; a = z[0]; f = X1['f']; print('抽查', X1['ts'][a - 1], '收', round(c[a - 1] / f[a - 1]), 'RSI2 %.1f' % rsi(c, 2)[a - 1], '多空點', round(X1['PV']['月'][a - 1] / f[a - 1]), '→', X1['ts'][a], '開', round(X1['O'][a] / f[a]), '多' if z[2] > 0 else '空', '出', X1['ts'][z[1]], round(X1['O'][z[1]] / f[z[1]]), z[6], f'毛 {z[3] * 100:+.2f}% 成本 {z[4] * 100:.3f}%', '核對', round(sum(q[3] - q[4] for q in T) * 100, 1), round(KP['月', 1][4].sum() * 100, 1))
