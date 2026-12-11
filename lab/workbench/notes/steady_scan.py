# 工作台觀察（未登記）：「勻速、無驚喜」訊號多面向拆解。只用奇數代碼 2005-01～2024-11-24。
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, matplotlib; matplotlib.use('Agg')
wb.plt = None
q = lambda: contextlib.redirect_stdout(io.StringIO())
with q(): wb.init()
d = wb._d(); U = wb.universe(min_amt_q=0.2, parity=1); um = wb._mask(U)
COST = 0.0077


def steady_f(r2=0.8, up=6, pb=-0.06):
    return (wb.f('trend_r2', n=20).shift(1) >= r2) & (wb.f('up_days', n=10).shift(1) >= up) & (wb.f('pullback', n=20, k=10).shift(1) >= pb)


sur = (wb.f('ret_z', n=20) >= 2.5) & (wb.f('vol_ratio', short=1, long=20) >= 2)
H = (5, 10, 20, 40, 60)
# 同日股池平均（收盤進 → t+1+h 開盤出）
UM = {}
for h in H:
    X = np.full((d.T, d.N), np.nan); X[:-(h + 1)] = d.Ofill[h + 1:]
    r = np.clip(X / d.C - 1, -0.6, 1.5); UM[h] = (r, np.nanmean(np.where(um & np.isfinite(r), r, np.nan), axis=1))


def evs(cond):
    with q(): T = wb.events(cond, exit=wb.Exit(hold=20), univ=U, entry='close', baseline=False)
    t, j = T.t.to_numpy(), T.j.to_numpy(); out = pd.DataFrame({'t': t, 'j': j, '日期': d.dates[t]})
    for h in H:
        r, m = UM[h]; out[f'r{h}'] = r[t, j] - COST; out[f'e{h}'] = r[t, j] - m[t]
    return out


def line(X, h=20):
    e = X[f'e{h}']; r = X[f'r{h}']
    return f"{len(X):>6,} 筆｜淨 {r.mean():+.2%}｜超額 {e.mean():+.2%}（中位 {e.median():+.2%}）｜勝率 {(r > 0).mean():.0%}｜左尾 {(e <= -0.15).mean():.1%}｜右尾 {(e >= 0.20).mean():.1%}"


def nwt(s, lag=3):
    s = s.dropna(); n = len(s); x = s - s.mean(); g = (x * x).sum() / n
    for k in range(1, lag + 1): g += 2 * (1 - k / (lag + 1)) * (x[k:].values * x[:-k].values).sum() / n
    return s.mean() / np.sqrt(g / n)


base = steady_f(); E = evs(base & ~sur)
print('＝＝ A. 整體（20 日）'); print(line(E))
print('\n＝＝ B. 持有天數曲線（超額平均／中位／淨勝率）')
for h in H: print(f'  {h:>2} 日：超額 {E[f"e{h}"].mean():+.2%}／中位 {E[f"e{h}"].median():+.2%}／淨勝率 {(E[f"r{h}"] > 0).mean():.0%}')
m = E.groupby(E['日期'].dt.to_period('M'))['e20'].mean()
print(f'\n＝＝ C. 時間穩定（20 日超額）：月序列 {len(m)} 個月、平均 {m.mean():+.2%}、NW t {nwt(m):.1f}、正月份 {(m > 0).mean():.0%}')
y = E.groupby(E['日期'].dt.year).agg(n=('e20', 'size'), e=('e20', 'mean'), med=('e20', 'median'))
print('  逐年：' + '、'.join(f'{k} {v.e:+.1%}' for k, v in y.iterrows()))
print(f'  正年份 {(y.e > 0).sum()}／{len(y)}；最差年 {y.e.idxmin()} {y.e.min():+.1%}')
for nm, a, b in (('2005–15', '2005', '2015-12-31'), ('2016–24', '2016', '2024-11-24')):
    X = E[(E['日期'] >= a) & (E['日期'] <= b)]; print(f'  {nm}：' + line(X))
# 屬性
t, j = E.t.to_numpy(), E.j.to_numpy()
bull = np.asarray(wb.f('mkt_bull').a, bool)[t]; ma200 = np.asarray(wb.f('mkt_above_ma', n=200).a, bool)[t]
tl = wb.f('tld').a; tlr = pd.DataFrame(np.where(um, tl, np.nan)).rank(axis=1, pct=True).to_numpy()[t, j]
dh = np.asarray(wb.f('dist_high', n=250).a)[t, j]; rh = np.asarray(wb.f('rev_high', m=3, lookback=24).a)[t, j]
amt = wb.f('amt').a; amr = pd.DataFrame(np.where(um, amt, np.nan)).rank(axis=1, pct=True).to_numpy()[t, j]
r20 = np.asarray(wb.f('ret', n=20).a)[t, j]; atp = np.asarray(wb.f('atrp').a)[t, j]; mk = d.mkt[j]
print('\n＝＝ D. 大盤狀態')
for lab, msk in (('多空點之上', bull), ('多空點之下', ~bull), ('大盤 200 日線上', ma200), ('大盤 200 日線下', ~ma200)): print(f'  {lab:<10}' + line(E[msk]))
print('\n＝＝ E. 個股屬性（三分組或二分）')
def tri(nm, v):
    ok = np.isfinite(v); qs = np.nanquantile(v[ok], [1 / 3, 2 / 3])
    for lab, msk in (('低', ok & (v <= qs[0])), ('中', ok & (v > qs[0]) & (v <= qs[1])), ('高', ok & (v > qs[1]))): print(f'  {nm}{lab:<2}' + line(E[msk]))
tri('T_ld 排名', tlr); tri('距 250 日高', dh); tri('成交額排名', amr); tri('近 20 日漲幅', r20); tri('波動 ATR%', atp)
print(f'  營收 3 月合計創 24 月新高  ' + line(E[np.nan_to_num(rh, nan=-1) >= 0])); print(f'  營收未創高              ' + line(E[~(np.nan_to_num(rh, nan=-1) >= 0)]))
for mm in ('twse', 'tpex'): print(f'  市場 {mm:<6}' + line(E[mk == mm]))
print(f'\n＝＝ F. 與既有策略重疊：T_ld 前 10% {np.mean(tlr >= 0.9):.0%}；距 250 日高 ≤ 5% {np.nanmean(dh >= -0.05):.0%}；營收創高 {np.nanmean(rh >= 0):.0%}')
print('\n＝＝ G. 參數高原（一次改一個；20 日超額）')
for lab, kw in (('基準 r2≥0.8 up≥6 pb≥−6%', {}), ('r2≥0.7', dict(r2=0.7)), ('r2≥0.9', dict(r2=0.9)), ('up≥5', dict(up=5)), ('up≥7', dict(up=7)), ('pb≥−4%', dict(pb=-0.04)), ('pb≥−8%', dict(pb=-0.08))):
    print(f'  {lab:<24}' + line(evs(steady_f(**kw) & ~sur)))
print('\n＝＝ H. 出場方式（淨報酬；收盤進）')
for ex in (wb.Exit(hold=20), wb.Exit(hold=60), wb.Exit(hold=60, trail_atr=3), wb.Exit(hold=60, when=wb.f('ma_dist', n=20) < 0), wb.Exit(hold=60, stop=0.08)):
    with q(): T = wb.events(base & ~sur, exit=ex, univ=U, entry='close', baseline=False)
    r = T['淨報酬']; print(f'  {ex!r:<40} 平均 {r.mean():+.2%} 中位 {r.median():+.2%} 勝率 {(r > 0).mean():.0%} 持有 {T["持有天數"].mean():.1f} 日 最差 5% {r.quantile(.05):+.1%}')
with q(): T = wb.events(base & ~sur, exit=wb.Exit(hold=20), univ=U, entry='open', baseline=False)
print(f'\n＝＝ I. 隔日開盤進（20 日淨）：平均 {T["淨報酬"].mean():+.2%} 中位 {T["淨報酬"].median():+.2%}（收盤進 {E.r20.mean():+.2%}／{E.r20.median():+.2%}）')
print(f'\n＝＝ J. 每天同時成立檔數（無冷卻）：', end='')
S = np.asarray(base.a, bool) & ~np.asarray(sur.a, bool) & um; ti = (d.dates >= '2005-01-01') & (d.dates <= '2024-11-24'); c = S[ti].sum(1)
print(f'平均 {c.mean():.1f} 檔、中位 {np.median(c):.0f}、0 檔的日子 {np.mean(c == 0):.0%}')
