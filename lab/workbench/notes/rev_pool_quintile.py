# 觀察 O-113（奇數）：營收股池依「之後 50 日淨報酬」同日分五組（事後分組），看各組買進當天的因子落點；再反過來用因子分組看報酬（可交易方向）。
import sys, io, contextlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
warnings.filterwarnings('ignore')
from data import Base
import wb, M122
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); B = Base(); assert list(B.keys) == list(d.keys); dates = pd.DatetimeIndex(d.dates); keys = np.asarray(B.keys).astype(str)
U, R4, V = np.asarray(B.get('U'), bool), np.asarray(B.get('R4M'), float), np.asarray(B.get('VALID'), bool)
ti = wb._sample_idx('2005-01-01', '2024-08-31', 'M11'); assert dates[min(ti[-1] + 51, len(dates) - 1)] <= pd.Timestamp('2024-11-24')
rowof = np.full(len(dates), -1); rowof[ti] = np.arange(len(ti)); cut = lambda a: np.asarray(a[ti], np.float32)      # 因子只留取樣日（省記憶體）
def g(_f, **k): a = cut(wb.f(_f, **k).a); wb._MEM.clear(); return a
sp = lambda a: cut(pd.DataFrame(d.C).ewm(span=a, adjust=False).mean().to_numpy())
ma = {n: g('ma_dist', n=n) for n in (20, 60)}
FAC = {'價格位置': {'距 52 週高': g('dist_high', n=250), '距 52 週低': g('dist_low', n=250), '離 20 日均線': ma[20], '離 60 日均線': ma[60], 'EMA12 比 EMA200': np.where(cut(np.isfinite(d.C).cumsum(0)) >= 200, sp(12) / sp(200) - 1, np.nan)},
       '動能': {'5 日漲幅': g('ret', n=5), '20 日漲幅': g('ret', n=20), '60 日漲幅': g('ret', n=60), '12−1 月動能': g('mom', n=250, skip=20), 'T_ld': cut(np.asarray(B.get('TLD'))), '直線度 R²（60 日）': g('trend_r2', n=60)},
       '波動與量': {'波動 ATR%': g('atrp', n=20), '20 日高低區間': g('range_pct', n=20), '量比 5／60 日': g('vol_ratio', short=5, long=60), '成交金額': g('amt', n=20)},
       '營收與獲利': {'R4 營收創高幅度': cut(R4), '單月年增': g('rev_yoy', m=1), '近 3 月年增': g('rev_yoy', m=3), '單月月增': g('rev_mom', m=1), '年增加速': g('rev_accel', m=3, k=3), '年增驚喜': g('rev_surprise')},
       '籌碼': {'外資 20 日買超': g('inst_net', who='foreign', n=20), '投信 20 日買超': g('inst_net', who='trust', n=20), '融資 20 日增減': g('margin_chg', n=20), '大戶 4 週增減': g('big_holder_chg'), '散戶 4 週增減': g('retail_chg')}}
Q5 = M122.fin_factors(dates)['Q5 毛利率創高']; Q5.columns = Q5.columns.astype(str); per = dates.to_period('M')
FAC['營收與獲利']['毛利率創高幅度'] = cut(Q5.reindex(columns=keys).reindex(index=per - 1).to_numpy(np.float32))
FL = {n: a for x in FAC.values() for n, a in x.items()}; F50, COST = wb._fwd(50), .0077
rows = []
for t in ti:
    j = np.nonzero(U[t] & np.isfinite(R4[t]))[0]
    if len(j) <= 50: continue
    j = j[(R4[t, j] >= np.quantile(R4[t, j], .9)) & V[t, j] & (d.parity[j] == 1) & np.isfinite(F50[t, j])]
    if len(j) >= 15: rows.append(pd.DataFrame({'t': t, 'j': j, 'r': F50[t, j] - COST} | {n: a[rowof[t], j] for n, a in FL.items()}))
D = pd.concat(rows, ignore_index=True); D['yr'] = dates[D.t].year; D['ex'] = D.yr <= 2015
q5 = lambda s: np.ceil(s.rank(pct=True, method='average') * 5 - 1e-9).clip(1, 5)
D['G'] = D.groupby('t').r.transform(q5).astype(int); D['x'] = D.r - D.groupby('t').r.transform('mean'); P = D.groupby('t')[list(FL)].rank(pct=True) * 100
D['lt'], D['rt'] = D.r <= -.2, D.r >= .3
print(f'{len(D):,} 筆、{D.t.nunique()} 個月、每月 {len(D) / D.t.nunique():.0f} 檔；{dates[D.t.min()].date()}～{dates[D.t.max()].date()}')
A = D.groupby('G').agg(筆數=('r', 'size'), 平均=('r', 'mean'), 中位=('r', 'median'), 期前=('r', lambda s: s[D.ex[s.index]].mean()), 期後=('r', lambda s: s[~D.ex[s.index]].mean()), 左尾=('lt', 'mean'), 右尾=('rt', 'mean')); print(A.round(4).to_string()); print('全池平均', round(D.r.mean(), 4), '中位', round(D.r.median(), 4), '左尾', round(D['lt'].mean(), 4), '右尾', round(D['rt'].mean(), 4))
ys = np.sort(D.yr.unique()); rng = np.random.default_rng(4); W = [np.bincount(rng.integers(0, len(ys), len(ys)), minlength=len(ys)) for _ in range(2000)]; yi = np.searchsorted(ys, D.yr)
def stat(val, k):       # 年別加總 → 年區塊重抽均值
    ok = k & np.isfinite(val); return np.bincount(yi[ok], val[ok], len(ys)), np.bincount(yi[ok], minlength=len(ys))
def lin(val, terms):    # terms: [(係數, 遮罩)]
    S = [(c, *stat(val, m)) for c, m in terms]; e = sum(c * s.sum() / n.sum() for c, s, n in S); b = [sum(c * (w @ s) / max(w @ n, 1) for c, s, n in S) for w in W]; return e, *np.percentile(b, [2.5, 97.5]), np.std(b)
G, ex, R, x = D.G.to_numpy(), D.ex.to_numpy(), [], D.x.to_numpy(); lt, rt = D['lt'].to_numpy(float), D['rt'].to_numpy(float); al = np.ones(len(D), bool); no1314 = ~D.yr.isin((2013, 2014)).to_numpy()
for c, fs in FAC.items():
    for n in fs:
        p = P[n].to_numpy(); o = {'類': c, '因子': n, '涵蓋': np.isfinite(p).mean()} | {f'G{i}': np.nanmean(p[G == i]) for i in range(1, 6)}
        e = lin(p, [(1, G == 5), (-1, G == 1)]); u = lin(p, [(.5, G == 1), (.5, G == 5), (-1, G == 3)]); o |= {'贏−輸': e[0], '贏−輸 z': e[0] / e[3], '前': np.nanmean(p[(G == 5) & ex]) - np.nanmean(p[(G == 1) & ex]), '後': np.nanmean(p[(G == 5) & ~ex]) - np.nanmean(p[(G == 1) & ~ex]), '兩端−中間': u[0], '兩端 z': u[0] / u[3]}
        q = D.groupby('t')[n].transform(q5).to_numpy(); h, l = q == 5, q == 1; v = lin(x, [(1, h), (-1, l)]); f = lambda m: (x[h & m].mean() - x[l & m].mean()) * 100
        o |= {f'Q{i}': x[q == i].mean() * 100 for i in range(1, 6)} | {'Q5−Q1': v[0] * 100, '低': v[1] * 100, '高': v[2] * 100, 'z': v[0] / v[3], 'Q前': f(ex), 'Q後': f(~ex), '去1314': f(no1314), '左尾Q1': lt[l].mean() * 100, '左尾Q5': lt[h].mean() * 100, '右尾Q1': rt[l].mean() * 100, '右尾Q5': rt[h].mean() * 100}; R.append(o)
R = pd.DataFrame(R); pd.set_option('display.width', 250); print('\n一、事後分組 → 因子落點（同日池內百分位，50＝中間）'); print(R[['因子', '涵蓋', 'G1', 'G2', 'G3', 'G4', 'G5', '贏−輸', '贏−輸 z', '前', '後', '兩端−中間', '兩端 z']].round(2).to_string(index=False))
print('\n二、因子分組 → 之後 50 日（同日去均值，點）'); print(R[['因子', 'Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q5−Q1', '低', '高', 'z', 'Q前', 'Q後', '去1314', '左尾Q1', '左尾Q5', '右尾Q1', '右尾Q5']].round(1).to_string(index=False))
print('\n三、各組因子實際數值（中位數）'); print(D.groupby('G')[list(FL)].median().T.round(3).to_string())
# 事後分組的分辨上限：全部因子同時預測報酬排名（同日百分位線性迴歸，奇偶年互為樣本外）
Z = (P.fillna(50) - 50).to_numpy(); yv = D.groupby('t').r.rank(pct=True).to_numpy() - .5; od = D.yr.to_numpy() % 2 == 1; pr = np.zeros(len(D))
for a in (od, ~od): b = np.linalg.solve(Z[a].T @ Z[a] + 1e5 * np.eye(Z.shape[1]), Z[a].T @ yv[a]); pr[~a] = Z[~a] @ b
D['pr'] = pr; ic = D.groupby('t').apply(lambda s: s.pr.corr(s.r, method='spearman')); D['pq'] = D.groupby('t').pr.transform(q5); print(f'\n四、全部因子合併（跨年樣本外）：月 IC 平均 {ic.mean():.3f}、t {ic.mean() / ic.std() * len(ic) ** .5:.1f}；分五組 50 日同日去均值', (D.groupby('pq').x.mean() * 100).round(2).to_dict(), '左尾', (D.groupby('pq')['lt'].mean() * 100).round(1).to_dict(), '右尾', (D.groupby('pq')['rt'].mean() * 100).round(1).to_dict())
print('落在預測最高組者，實際組別分布', (D[D.pq == 5].G.value_counts(normalize=True).sort_index() * 100).round(0).to_dict())
# 五、同時控制（同日百分位迴歸，係數＝由最低到最高百分位的 50 日報酬差）；六、只看距高 ≤5%（X1 主候選條件之一）
KEY = ['距 52 週高', 'T_ld', '年增驚喜', '量比 5／60 日', '毛利率創高幅度', '波動 ATR%', '單月年增', '投信 20 日買超']
def multi(D_, P_, tag):
    X_ = P_[KEY].fillna(50).to_numpy() / 100; X_ = X_ - pd.DataFrame(X_).groupby(D_.t.to_numpy()).transform('mean').to_numpy(); yv_ = (D_.r - D_.groupby('t').r.transform('mean')).to_numpy(); yy = D_.yr.to_numpy()
    fit = lambda ks: np.linalg.solve(sum(XX[k] for k in ks), sum(XY[k] for k in ks)); XX = {k: X_[yy == k].T @ X_[yy == k] for k in ys}; XY = {k: X_[yy == k].T @ yv_[yy == k] for k in ys}
    b = fit(ys); bs = np.array([fit(rng.choice(ys, len(ys))) for _ in range(1000)]); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    print(f'\n{tag}（{len(D_):,} 筆、每月 {len(D_) / D_.t.nunique():.0f} 檔）'); print(pd.DataFrame({'因子': KEY, '係數': b * 100, '低': lo * 100, '高': hi * 100, 'z': b / bs.std(0), '前': fit([k for k in ys if k <= 2015]) * 100, '後': fit([k for k in ys if k > 2015]) * 100}).round(1).to_string(index=False))
multi(D, P, '五、整個營收池，同時控制 8 個因子')
nh = D['距 52 週高'] >= -.05; E_ = D[nh].copy(); E_ = E_[E_.groupby('t').r.transform('size') >= 8].copy(); PE = E_.groupby('t')[list(FL)].rank(pct=True) * 100; multi(E_, PE, '六、只看距高 ≤5%')
E_['x'] = E_.r - E_.groupby('t').r.transform('mean'); print('距高 ≤5% 平均', round(E_.r.mean() * 100, 2), '左尾', round(E_['lt'].mean() * 100, 1), '右尾', round(E_['rt'].mean() * 100, 1))
for n in ('T_ld', '年增驚喜', '量比 5／60 日', '波動 ATR%', '毛利率創高幅度'):
    z = np.ceil(PE[n] / 100 * 3 - 1e-9).clip(1, 3); print(n, '三等分（低→高）同日去均值', (E_.groupby(z).x.mean() * 100).round(1).tolist(), '左尾', (E_.groupby(z)['lt'].mean() * 100).round(1).tolist(), '右尾', (E_.groupby(z)['rt'].mean() * 100).round(1).tolist())
# 七、輸家組 vs 贏家組能不能事前分開：波動最高 1/5 內，各因子的贏−輸
q = D.groupby('t')['波動 ATR%'].transform(q5); hv = q == 5; print('\n七、波動最高 1/5 內：落在 G1／G5 比例', round((G[hv] == 1).mean(), 3), round((G[hv] == 5).mean(), 3), '；波動最低 1/5 內', round((G[q == 1] == 1).mean(), 3), round((G[q == 1] == 5).mean(), 3))
H = D[hv]; PH = P[hv]; print({n: round(PH[n][H.G == 5].mean() - PH[n][H.G == 1].mean(), 1) for n in FL})
