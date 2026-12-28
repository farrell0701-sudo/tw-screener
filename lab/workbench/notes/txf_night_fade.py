"""O-207：夜盤走過頭 → 日盤反向（O-200 線索：夜盤 |漲跌| >1% 共 60 次，日盤反向每次毛 +0.49%）
【執行前覆盤，寫於看本程式任何結果之前】
 重要：線索就是在 2017-05～2020 看到的 → 本項在同一段算出的任何好數字都是**樣本內**，不是驗證；真正的檢驗只有 2021～2024-11（只看一次，本程式不讀）。
 反證先講：①60 次裡很多在 2020-02～04 ②O-200 同時看到「夜收→日開跳空後，日盤延續」，方向相反 ③2007～2015 日盤「跳空 → 當日日盤」沒有顯著反向 ④門檻 1% 是看過三個門檻後最好的一個。
 定義：夜盤漲跌＝夜盤第一分鐘開盤 → 夜盤最後收盤（05:00 已知）。|漲跌| >1% → 隔天日盤 08:46 開盤反向進場（08:45 那分鐘先不搶）、13:44 收盤出場，不留倉、1 倍。只取有夜盤的交易日。
 成本：來回 3.6 點＋期交稅十萬分之四。
 格子（事前列完 12 格，不挑最好的）：主規則；門檻 0.75%、1.5%；依波動調整（|夜盤| >1.5×前 60 個夜盤標準差）；08:45 開盤進；10:00 出；12:00 出；停損 1%；停利停損各 1%；改用「前一日日盤收盤 → 08:45 開盤」整段隔夜 >1%；只做空（夜盤大漲後）；只做多（夜盤大跌後）。
 重現檢查：2011～2016（沒有夜盤）用「前日收盤→今日開盤 >1%」反向——機制相同（隔夜走過頭），資料不同；這段 O-201 用過別種規則。
 對照：隨機方向 20,000 次（同樣那些日子、方向亂猜）→ 反向比亂猜好多少。
【要不要打開 2021～2024-11 的標準】全部滿足才建議打開：①勝過 97.5% 隨機方向 ②去 2020-02～04 後扣成本 t ≥2 ③2017–18、2019–20 扣成本皆正 ④門檻 0.75%、1.5%、依波動調整三格扣成本皆正 ⑤2011～2016 隔夜版扣成本為正。
【使用者標準】淨夏普 >1.5、與 X1＋SP 相關 <0.40、X1＋SP 最差 10% 週平均 >0。
事前預期：①過 85% ②過 45% ③過 65% ④過 55% ⑤過 40%；五項全過約 15%。去危機後淨夏普 0.8～1.2。X1＋SP 大跌週：不確定，偏向約 0（反向做多會接到連續下跌）。"""
import numpy as np, pandas as pd; from scipy.stats import skew
from txf_snr_fresh import load, LAB
pd.set_option('display.width', 280); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.max_columns', 40)
def days_(x, night):
    o, h, l, c = x['M']; ts = pd.DatetimeIndex(x['ts']); mi = (ts.hour * 60 + ts.minute).to_numpy(); isd = (mi >= 525) & (mi <= 825); td = x['td']; R = []; pc = np.nan
    for d in x['days']:
        a = np.searchsorted(td, np.datetime64(d)); b = np.searchsorted(td, np.datetime64(d), 'right'); ix = np.arange(a, b); D_ = ix[isd[a:b]]; N_ = ix[~isd[a:b]]
        if len(D_) < 200: pc = c[D_[-1]] if len(D_) else pc; continue
        e = D_[mi[D_] >= 526][0]; q = D_[mi[D_] <= 824]
        R.append(dict(d=d, 夜=(c[N_[-1]] / o[N_[0]] - 1) * 100 if len(N_) > 300 else np.nan, 隔夜=(o[D_[0]] / pc - 1) * 100, 收夜開=(c[N_[-1]] and o[D_[0]] / c[N_[-1]] - 1) * 100 if len(N_) > 300 else np.nan, i45=D_[0], e=e, x=q[-1], x10=D_[mi[D_] >= 600][0], x12=D_[mi[D_] >= 720][0], cost=(3.6 / x['raw'][e] + 4e-5) * 100)); pc = c[D_[-1]]
    return pd.DataFrame(R).set_index('d')
def trade(x, T, s, entry='e', out='x', sl=None, tp=None):
    o, h, l, c = x['M']; r = []
    for (_, z), k in zip(T.iterrows(), s):
        i, j = int(z[entry]), int(z[out]); p = o[i]; g = k * ((o[j] if out != 'x' else c[j]) / p - 1) * 100
        if sl or tp:
            for m in range(i, j + 1):
                ad = (p - l[m] if k > 0 else h[m] - p) / p * 100; fv = (h[m] - p if k > 0 else p - l[m]) / p * 100
                if sl and ad >= sl: g = min(-sl, k * (o[m] / p - 1) * 100) if m > i else -sl; break
                if tp and fv >= tp: g = max(tp, k * (o[m] / p - 1) * 100) if m > i else tp; break
        r.append(g)
    return np.array(r)
X = load(2017, 2020, '2017-05-15', '2020-12-31', ('day', 'night')); A = days_(X, True); D = X['days']; Y = load(2011, 2016, '2011-01-01', '2016-12-31', ('day',)); A0 = days_(Y, False)
B = pd.read_pickle(LAB / 'cache/x1sp_daily.pkl'); Bx = B['組合'].reindex(D).fillna(0); mk = B['大盤'].reindex(D).fillna(0); wk = pd.Series(D).dt.to_period('W').astype(str).to_numpy(); w = lambda v: pd.Series(np.log1p(np.asarray(v))).groupby(wk).sum(); bw = w(Bx); worst = bw <= bw.quantile(.1)
sh = lambda v: v.mean() / v.std() * 246 ** .5; eq = lambda v: np.cumprod(1 + v); mdd = lambda v: (eq(v) / np.maximum.accumulate(np.r_[1, eq(v)])[1:] - 1).min(); rng = np.random.default_rng(207)
vs = A.夜.rolling(60).std().shift(1); cri = lambda ix: np.asarray((ix >= '2020-02-01') & (ix <= '2020-04-30'))
def sel(col, th, side=0): v = A[col]; m = (v.abs() > th) & v.notna(); m &= (v > 0) if side > 0 else (v < 0) if side < 0 else True; return A[m], -np.sign(v[m]).to_numpy()
SP_ = [('主規則 夜盤>1%', *sel('夜', 1), {}), ('門檻 0.75%', *sel('夜', .75), {}), ('門檻 1.5%', *sel('夜', 1.5), {}), ('依波動 >1.5σ', *sel('夜', 1.5 * vs), {}), ('08:45 進', *sel('夜', 1), dict(entry='i45')), ('10:00 出', *sel('夜', 1), dict(out='x10')), ('12:00 出', *sel('夜', 1), dict(out='x12')), ('停損 1%', *sel('夜', 1), dict(sl=1)), ('停利1%停損1%', *sel('夜', 1), dict(sl=1, tp=1)), ('整段隔夜>1%', *sel('隔夜', 1), {}), ('只做空（夜漲後）', *sel('夜', 1, 1), {}), ('只做多（夜跌後）', *sel('夜', 1, -1), {})]
rows = []; K = {}
for nm, T, s, kw in SP_:
    g = trade(X, T, s, **kw); n = g - T.cost.to_numpy(); c_ = cri(T.index); yr = T.index.year; h1 = yr <= 2018; v = pd.Series(n / 100, T.index).reindex(D).fillna(0).to_numpy(); K[nm] = (T, s, g, n, v); f = np.abs(g) * rng.choice([-1, 1], (20000, len(g))) if not kw.get('tp') and not kw.get('sl') else None; t_ = lambda z: z.mean() / z.std(ddof=1) * len(z) ** .5; vv = v[~cri(D)]
    rows.append(dict(格=nm, 次=len(g), 勝率淨=(n > 0).mean() * 100, 每次毛=g.mean(), 每次淨=n.mean(), 中位淨=np.median(n), t淨=t_(n), 勝隨機=(f.mean(1) < g.mean()).mean() * 100 if f is not None else np.nan, 危機次=c_.sum(), 去危機淨=n[~c_].mean(), 去危機t=t_(n[~c_]), 淨1718=n[h1].mean(), 淨1920=n[~h1].mean(), 夏普=sh(v), 去危機夏普=sh(vv), 年化=(eq(v)[-1] ** (246 / len(v)) - 1) * 100, 回撤=mdd(v) * 100, 偏態=skew(n), 相關=np.corrcoef(v, Bx)[0, 1], 最差週=np.expm1(w(v)[worst]).mean() * 100))
R = pd.DataFrame(rows); print(f'交易日 {len(D)}、有夜盤 {A.夜.notna().sum()}、成本中位 {A.cost.median():.3f}%'); print(R.round(2).to_string(index=False))
T, s, g, n, v = K['主規則 夜盤>1%']; q = np.sort(n)
print('\n【主規則賺賠分布，扣成本 %】分位 5/25/50/75/95：', np.quantile(n, [.05, .25, .5, .75, .95]).round(2), '最好 5 筆', q[-5:].round(1), '最差 5 筆', q[:5].round(1), f'｜去最好 5 筆與最差 5 筆後 每次 {q[5:-5].mean():+.2f}'); bins = [-9, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 9]; print('  直方', dict(zip([f'{a}~{b}' for a, b in zip(bins[:-1], bins[1:])], np.histogram(n, bins)[0].tolist())))
print('  分年', {int(y): (int((T.index.year == y).sum()), round(float(n[T.index.year == y].mean()), 2), round(float(n[T.index.year == y].sum()), 1)) for y in sorted(set(T.index.year))}, '（次、每次、合計）；最長連賠', max(len(z) for z in ''.join('1' if a < 0 else '0' for a in n).split('0')))
o, c = X['M'][0], X['M'][3]; P = [(lab, np.mean([k * (c[int(z.e) + m] / o[int(z.e)] - 1) * 100 for (_, z), k in zip(T.iterrows(), s) if int(z.e) + m <= z.x])) for lab, m in (('08:50', 4), ('09:00', 14), ('09:30', 44), ('10:00', 74), ('11:00', 134), ('12:00', 194), ('13:00', 254), ('13:44', 298))]; print('  進場後平均走勢（毛）', [(a, round(b, 2)) for a, b in P])
print('\n【X1＋SP 大跌時】'); ww = w(v)[worst]; cnt = pd.Series(np.isin(D, T.index)).groupby(wk).sum()[worst]; Z = pd.DataFrame({'X1SP': np.expm1(bw[worst]) * 100, '本策略': np.expm1(ww) * 100, '次': cnt}).sort_values('X1SP'); print(Z.round(2).to_string()); print('  有交易的最差週', int((cnt > 0).sum()), '/', int(worst.sum()))
bd = Bx[T.index].to_numpy() * 100; print('  出訊號當天 X1＋SP 平均 %.2f%%；夜跌後做多 那天 X1＋SP %.2f%%、夜漲後做空 那天 %.2f%%' % (bd.mean(), bd[s > 0].mean(), bd[s < 0].mean())); L_ = Bx.to_numpy() <= np.quantile(Bx, .05); print('  X1＋SP 最差 5%% 的 %d 天：本策略有部位 %d 天、平均 %.2f%%' % (L_.sum(), (v[L_] != 0).sum(), v[L_][v[L_] != 0].mean() * 100))
for k in (.25, .5, 1): print(f'  疊加 {k} 倍：夏普 {sh(Bx.to_numpy()):.2f}→{sh(Bx.to_numpy() + k * v):.2f}、回撤 {mdd(Bx.to_numpy()):.1%}→{mdd(Bx.to_numpy() + k * v):.1%}')
print('\n【重現 2011～2016：隔夜（前收→08:45 開）反向，08:46 進】')
for th in (.75, 1, 1.5):
    m = A0.隔夜.abs() > th; T0 = A0[m]; s0 = -np.sign(T0.隔夜).to_numpy(); g0 = trade(Y, T0, s0); n0 = g0 - T0.cost.to_numpy(); print(f'  >{th}%：{len(g0)} 次、毛 {g0.mean():+.3f}%、淨 {n0.mean():+.3f}%（t {n0.mean() / n0.std(ddof=1) * len(n0) ** .5:+.1f}）、勝率 {(n0 > 0).mean():.0%}；前半 {n0[:len(n0) // 2].mean():+.2f} 後半 {n0[len(n0) // 2:].mean():+.2f}；夜漲後空 {n0[s0 < 0].mean():+.2f}、夜跌後多 {n0[s0 > 0].mean():+.2f}')
m = R.set_index('格'); a = m.loc['主規則 夜盤>1%']; g0 = A0[A0.隔夜.abs() > 1]; n0 = trade(Y, g0, -np.sign(g0.隔夜).to_numpy()) - g0.cost.to_numpy()
print('\n標準 ①勝隨機②去危機t③兩半④鄰居⑤重現', ['✓' if z else '✗' for z in (a.勝隨機 >= 97.5, a.去危機t >= 2, a.淨1718 > 0 and a.淨1920 > 0, (m.loc[['門檻 0.75%', '門檻 1.5%', '依波動 >1.5σ'], '每次淨'] > 0).all(), n0.mean() > 0)], '｜使用者 夏普/相關/最差週', ['✓' if z else '✗' for z in (a.夏普 > 1.5, a.相關 < .4, a.最差週 > 0)])
for i in (3, 40): z = T.iloc[i]; f = X['f'][int(z.e)]; print('抽查', str(T.index[i])[:10], f'夜盤 {z.夜:+.2f}%', '空' if s[i] < 0 else '多', X['ts'][int(z.e)], round(o[int(z.e)] / f), '出', X['ts'][int(z.x)], round(c[int(z.x)] / f), f'毛 {g[i]:+.2f}%')
