# 觀察 O-143（奇數）：近 200 日最強動能股離 52 週高的平均距離，能否預測大盤（使用者提出）
# 事前寫定（門檻沿用 M-487／M-488）：
#   訊號 X＝股池（奇數、成交額 ≥20% 分位）內 200 日報酬最高 25 檔（≒全市場前 50 檔的嚴格度）的「收盤 ÷ 近 250 日最高收盤 − 1」平均；對照 10／50／100 檔、隨機＝全股池平均、20 日前選好的那批
#   目標＝加權報酬指數 t+1 收盤 → t+21 收盤（20 日，主）、t+61（60 日）；風險＝之後 60 日內最大跌幅 ≤ −10%；訊號 2005-01 起，止於 60 日結果不越過 2024-11-24 的最後一天
#   ①報酬：最近高 1/5 − 最離高 1/5（切點 2005–15 定），兩期同號、|差| 都 ≥1.0 點、60 日區塊抽樣 95% 不含 0
#   ②風險：兩組 60 日跌 ≥10% 比例，兩期同方向且 ≥1.5 倍
#   ③增量：控制大盤自己離 250 日高、20 日波動後，X 係數兩期同號且全期 95% 不含 0
#   ④背離：大盤離高 ≤3% 時，X 最低 1/3 vs 其餘（同大盤狀態內），兩期同號、|差| ≥1.0 點、95% 不含 0
import sys, io, contextlib, warnings, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
warnings.filterwarnings('ignore')
import wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init(); um = wb._mask(wb.universe(min_amt_q=0.2)); R2 = np.asarray(wb.f('ret', n=200).a, float); DH = np.asarray(wb.f('dist_high', n=250).a, float)
d = wb._d(); dates = pd.DatetimeIndex(d.dates); T = len(dates); assert (d.parity[um.any(0)] == 1).all(); tr = np.asarray(d.taiex_tr, float); C = pd.DataFrame(d.C).ffill().to_numpy()
i0, i1 = int(dates.searchsorted(pd.Timestamp('2005-01-01'))), int(dates.searchsorted(pd.Timestamp('2024-11-24'), side='right')) - 61; assert dates[i1 - 1 + 61] <= pd.Timestamp('2024-11-24'); H = pd.DataFrame(C).rolling(250, min_periods=200).max().to_numpy(); DF = C / H - 1
def sig(n, lag=0):
    x = np.full(T, np.nan)
    for t in range(i0 - 30, i1):
        s = t - lag; j = np.nonzero(um[s] & np.isfinite(R2[s]) & np.isfinite(DH[s]))[0]
        if len(j) >= 200: x[t] = np.nanmean(DF[t, j[np.argpartition(-R2[s, j], n)[:n]]])
    return x
X = {'前 25（主）': sig(25), '前 10': sig(10), '前 50': sig(50), '前 100': sig(100), '前 25・20 日前選好': sig(25, 20)}; al = np.full(T, np.nan)
for t in range(i0 - 30, i1): j = um[t] & np.isfinite(DH[t]); al[t] = DH[t, j].mean()
X['全股池平均（對照）'] = al
ix = np.arange(i0, i1); f = lambda h: tr[ix + 1 + h] / tr[ix + 1] - 1; F20, F60 = f(20), f(60); mdd = np.array([(tr[t + 1:t + 62] / tr[t + 1]).min() - 1 for t in ix]); CR = (mdd <= -.1).astype(float)
s_ = pd.Series(tr); MH = (s_ / s_.rolling(250).max() - 1).to_numpy()[ix]; MV = s_.pct_change().rolling(20).std().to_numpy()[ix]; yr = dates[ix].year.to_numpy(); E = yr <= 2015
n = len(ix); L = 60; rng = np.random.default_rng(8); blk = np.arange(n) // L; nb = blk.max() + 1; W = np.array([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(3000)])
def df(v, a, b): g = lambda m: (np.bincount(blk[m], v[m], nb), np.bincount(blk[m], minlength=nb)); (s, c), (u, w) = g(a), g(b); z = W @ s / np.maximum(W @ c, 1) - W @ u / np.maximum(W @ w, 1); return v[a].mean() - v[b].mean(), *np.percentile(z, [2.5, 97.5])
q = lambda v: f'{v[0] * 100:+.2f}（{v[1] * 100:+.2f}～{v[2] * 100:+.2f}）'; p2 = lambda v, a, b: f'{(v[a & E].mean() - v[b & E].mean()) * 100:+.2f}／{(v[a & ~E].mean() - v[b & ~E].mean()) * 100:+.2f}'
def reg(Y, cols):
    Z = np.c_[np.ones(n), *cols]; z = Z.copy(); z[:, 1:] = (Z[:, 1:] - Z[:, 1:].mean(0)) / Z[:, 1:].std(0); G = np.array([z[blk == k].T @ z[blk == k] for k in range(nb)]); h = np.array([z[blk == k].T @ Y[blk == k] for k in range(nb)]); b = np.linalg.solve(G.sum(0), h.sum(0)); bs = np.array([np.linalg.solve(np.tensordot(w, G, 1), w @ h) for w in W[:1500]]); o = [np.linalg.lstsq(z[m], Y[m], rcond=None)[0][1] for m in (E, ~E)]; return f'{b[1] * 100:+.2f}（{np.percentile(bs[:, 1], 2.5) * 100:+.2f}～{np.percentile(bs[:, 1], 97.5) * 100:+.2f}；{o[0] * 100:+.2f}／{o[1] * 100:+.2f}）'
x0 = X['前 25（主）'][ix]; print(f'訊號日 {n}（{dates[i0].date()}～{dates[i1 - 1].date()}）；主訊號 平均 {x0.mean():.1%}、中位 {np.median(x0):.1%}、最低 {x0.min():.1%}（{dates[ix[x0.argmin()]].date()}）、最高 {x0.max():.1%}；與大盤離高相關 {np.corrcoef(x0, MH)[0, 1]:.2f}、與全股池平均 {np.corrcoef(x0, al[ix])[0, 1]:.2f}')
print('\n一、五組（切點用 2005–15；1＝離高最遠）：大盤 20／60 日平均 %、60 日內跌 ≥10% 比例'); cut = np.quantile(x0[E], [.2, .4, .6, .8]); g = np.digitize(x0, cut)
print(pd.DataFrame([{'組': k + 1, 'X 範圍': f'{x0[g == k].min():.1%}～{x0[g == k].max():.1%}', '日數 05–15/16–24': f'{(E & (g == k)).sum()}/{(~E & (g == k)).sum()}', **{f'{a}日 {nm}': f'{v[m & (g == k)].mean() * 100:+.2f}' for a, v in ((20, F20), (60, F60)) for nm, m in (('05–15', E), ('16–24', ~E))}, **{f'跌≥10% {nm}': f'{CR[m & (g == k)].mean():.0%}' for nm, m in (('05–15', E), ('16–24', ~E))}, '大盤離高': f'{MH[g == k].mean():.1%}'} for k in range(5)]).to_string(index=False))
print('無條件：20 日', *(f'{F20[m].mean() * 100:+.2f}' for m in (E, ~E)), '60 日', *(f'{F60[m].mean() * 100:+.2f}' for m in (E, ~E)), '跌≥10%', *(f'{CR[m].mean():.0%}' for m in (E, ~E)))
print('\n二、各版本：最近高 1/5 − 最離高 1/5（全期差 95%；05–15／16–24），及控制大盤離高＋波動後每 1 標準差的 20 日係數')
for nm, v in X.items():
    x = v[ix]; c = np.quantile(x[E], [.2, .8]); hi, lo = x >= c[1], x < c[0]; r = [CR[lo & m].mean() / max(CR[hi & m].mean(), 1e-9) for m in (E, ~E)]
    print(f'{nm}：20 日 {q(df(F20, hi, lo))}；{p2(F20, hi, lo)}｜60 日 {q(df(F60, hi, lo))}；{p2(F60, hi, lo)}｜跌≥10% 離高 {CR[lo & E].mean():.0%}／{CR[lo & ~E].mean():.0%}、近高 {CR[hi & E].mean():.0%}／{CR[hi & ~E].mean():.0%}｜單獨 {reg(F20, [x])}｜控制後 {reg(F20, [x, MH, MV])}')
print('主訊號 60 日：單獨', reg(F60, [x0]), '控制後', reg(F60, [x0, MH, MV])); print('主訊號去掉 2008–09：', end=''); k = (yr != 2008) & (yr != 2009); print(f'{p2(np.where(k, F20, np.nan)[k] if False else F20, (g == 4) & k, (g == 0) & k)}（20 日）、{p2(F60, (g == 4) & k, (g == 0) & k)}（60 日）、跌≥10% 離高 {CR[(g == 0) & k & E].mean():.0%}')
print('\n三、變化：10／20 日變化 最高 1/5 − 最低 1/5')
for w in (10, 20):
    for nm in ('前 25（主）', '前 25・20 日前選好'): v = X[nm]; dx = v[ix] - v[ix - w]; c = np.nanquantile(dx[E], [.2, .8]); hi, lo = dx >= c[1], dx < c[0]; print(f'{w} 日・{nm}：20 日 {q(df(F20, hi, lo))}；{p2(F20, hi, lo)}｜60 日 {q(df(F60, hi, lo))}；{p2(F60, hi, lo)}')
print('\n四、背離')
for nm in ('前 25（主）', '前 25・20 日前選好', '全股池平均（對照）'):
    x = X[nm][ix]
    for t_, S in (('大盤離高 ≤3%', MH >= -.03), ('大盤離高 3～10%', (MH < -.03) & (MH >= -.1)), ('大盤離高 >10%', MH < -.1)):
        lo, hi = np.zeros(n, bool), np.zeros(n, bool)
        for m in (E, ~E): c = np.quantile(x[S & m], [1 / 3, 2 / 3]); lo |= S & m & (x < c[0]); hi |= S & m & (x >= c[1])
        rs = S & ~lo; print(f'{nm}・{t_}（{S.sum()} 日）：領頭股離高最遠 1/3 − 其餘 20 日 {q(df(F20, lo, rs))}；{p2(F20, lo, rs)}｜60 日 {q(df(F60, lo, rs))}；{p2(F60, lo, rs)}｜跌≥10% {CR[lo & E].mean():.0%}／{CR[lo & ~E].mean():.0%} vs {CR[rs & E].mean():.0%}／{CR[rs & ~E].mean():.0%}')
print('\n五、同步還是領先：X 的 20 日變化 vs 大盤 20 日報酬（大盤往後移 k 日；k<0＝大盤先動）'); dx = x0 - X['前 25（主）'][ix - 20]; r20 = lambda k: tr[np.minimum(ix + k, T - 1)] / tr[ix + k - 20] - 1; print('  '.join(f'k={k:+d}：{np.corrcoef(dx, r20(k))[0, 1]:+.2f}' for k in (-40, -20, -10, 0, 10, 20, 40, 60)))
print('\n六、當開關：X ≥ 2005–15 第 20 百分位才持有大盤（隔日收盤生效、未扣成本）'); r = tr[ix + 2] / tr[ix + 1] - 1
def st(z): w = np.cumprod(1 + z); a = w[-1] ** (252 / len(z)) - 1; m_ = (w / np.maximum.accumulate(np.r_[1, w])[1:] - 1).min(); return f'{a * 100:.1f}%／{m_ * 100:.1f}%／{a / -m_:.2f}'
ma = (s_ > s_.rolling(200).mean()).to_numpy()[ix]
for nm, o in (('一直持有', np.ones(n, bool)), ('X 不在最離高 1/5', g > 0), ('X 不在最近高 1/5', g < 4), ('大盤 200 日線上', ma)): print(f'{nm}：05–15 {st((r * o)[E])}；16–24 {st((r * o)[~E])}；持有 {o.mean():.0%}、換手 {int((np.diff(o.astype(int)) != 0).sum())} 次')
print('\nCHART', json.dumps(dict(e=[round(F20[E & (g == k)].mean() * 100, 2) for k in range(5)], l=[round(F20[~E & (g == k)].mean() * 100, 2) for k in range(5)])))
# ===== 以下為看過結果後的補充檢查（觀察，不改事前判準）=====
print('\n七、風險那項是不是大盤狀態造成的（60 日內跌 ≥10%；全期差、95%；05–15／16–24）')
for nm, x in (('領頭股 X', x0), ('大盤自己離高', MH), ('大盤 20 日波動（負）', -MV)):
    c = np.quantile(x[E], [.2, .8]); print(f'{nm}：最弱 1/5 − 最強 1/5 {q(df(CR, x < c[0], x >= c[1]))}；{p2(CR, x < c[0], x >= c[1])}')
print('每 1 標準差對大跌機率（點）：X 單獨', reg(CR, [x0]), '；控制大盤離高＋波動', reg(CR, [x0, MH, MV]), '；大盤離高（控制 X＋波動）', reg(CR, [MH, x0, MV]))
print('\n八、目標外：廣度背離（大盤離高 ≤10% 時，一般股票相對大盤的落後程度）'); near = MH >= -.1
ab = np.full(T, np.nan); nh = np.full(T, np.nan); M200 = np.asarray(wb.f('ma_dist', n=200).a, float); med_ = np.full(T, np.nan)
for t in range(i0 - 30, i1): j = um[t] & np.isfinite(DH[t]); ab[t] = np.nanmean(np.where(np.isfinite(M200[t, j]), M200[t, j] > 0, np.nan)); nh[t] = (DH[t, j] >= -.05).mean(); med_[t] = np.median(DH[t, j])
ep = lambda m: int((np.diff(np.r_[-999, np.nonzero(m)[0]]) > 20).sum())
for nm, v in (('平均離高 − 大盤離高', al[ix] - MH), ('中位離高 − 大盤離高', med_[ix] - MH), ('站上 200 日線比例', ab[ix]), ('離高 5% 內比例', nh[ix]), ('領頭股離高 − 大盤離高', x0 - MH)):
    lo = np.zeros(n, bool); c = np.quantile(v[near & E], 1 / 3); lo = near & (v < c); rs = near & ~lo                                                                # 切點只用 2005–15
    print(f'{nm}（切點 {c:.3f}；背離 {(lo & E).sum()}／{(lo & ~E).sum()} 日、獨立段 {ep(lo & E)}／{ep(lo & ~E)}）：20 日 {F20[lo & E].mean() * 100:+.2f}／{F20[lo & ~E].mean() * 100:+.2f} vs {F20[rs & E].mean() * 100:+.2f}／{F20[rs & ~E].mean() * 100:+.2f}，差 {q(df(F20, lo, rs))}｜60 日 {F60[lo & E].mean() * 100:+.2f}／{F60[lo & ~E].mean() * 100:+.2f} vs {F60[rs & E].mean() * 100:+.2f}／{F60[rs & ~E].mean() * 100:+.2f}，差 {q(df(F60, lo, rs))}｜跌≥10% {CR[lo & E].mean():.0%}／{CR[lo & ~E].mean():.0%} vs {CR[rs & E].mean():.0%}／{CR[rs & ~E].mean():.0%}')
v = al[ix] - MH; c = np.quantile(v[near & E], 1 / 3); lo = near & (v < c); print('逐年（平均離高版）背離日數｜背離 60 日 %｜其餘（近高）60 日 %：', '；'.join(f'{y} {(lo & (yr == y)).sum()}｜{F60[lo & (yr == y)].mean() * 100:+.1f}｜{F60[near & ~lo & (yr == y)].mean() * 100:+.1f}' for y in range(2005, 2025) if (lo & (yr == y)).sum() >= 5 and (near & ~lo & (yr == y)).sum() >= 5), '；只有背離的年份', [y for y in range(2005, 2025) if (lo & (yr == y)).sum() >= 5 and (near & ~lo & (yr == y)).sum() < 5])
for nm, o in (('背離時空手', ~lo), ('大盤 200 日線上', ma)): print(f'{nm}：05–15 {st((r * o)[E])}；16–24 {st((r * o)[~E])}；持有 {o.mean():.0%}、換手 {int((np.diff(o.astype(int)) != 0).sum())} 次')
