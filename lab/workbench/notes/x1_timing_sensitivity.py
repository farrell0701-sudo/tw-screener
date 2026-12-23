# 觀察 O-133（奇數）：X1 主候選對買賣日期的敏感度——首個週三（≥12 日）、月底、每月第 k 個交易日全掃（使用者提出）。
# 名單＝成交日前一交易日收盤決定、成交日開盤買賣；1／max(n,5)、來回 1.07%。沿用 x1_parity_gap 開頭。
from pathlib import Path
import json
f_ = Path(__file__).resolve().parent / 'x1_parity_gap.py'; s9 = f_.read_text(encoding='utf-8'); exec(s9[:s9.index("PER = []")].replace("'2024-12-31'", "'2024-11-24'"))
CUTI = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right')); S0 = int(dt.searchsorted(pd.Timestamp('2005-01-01'))); wd = np.asarray(dt.dayofweek); dom = np.asarray(dt.day); C1, MN = .00535, 5
A0, A1 = int(dt.searchsorted(pd.Timestamp('2005-03-01'))), CUTI                       # 全部版本用同一段日曆
def base_days(): return [t for t in X.rd if dt[t] >= pd.Timestamp('2004-12-01') and t + 1 < CUTI]
LC = {}
def lst(t):
    if t not in LC: j = X.lists(t); LC[t] = j[par[j]]
    return LC[t]
def run(ex, hold=None, sell_prev=False):
    """ex＝成交日（開盤買）；hold＝抱幾個交易日後開盤賣（到下次成交日為止）；sell_prev＝下次成交日前一天收盤全賣。回傳 A0～A1 日報酬。"""
    ex = [e for e in ex if S0 <= e < CUTI]; r = np.ones(len(dt)); w0 = {}; rec = []
    for i, e in enumerate(ex):
        nxt = ex[i + 1] if i + 1 < len(ex) else CUTI - 1; j = lst(e - 1); j = j[X.V[e, j] & (X.OA[e, j] > 0) & ~X.LU[e, j]]; n = len(j); w = 1 / max(n, MN)
        s = nxt if hold is None else min(nxt, e + hold); d_ = dict.fromkeys(j.tolist(), w); ch = sum(abs(d_.get(k, 0) - w0.get(k, 0)) for k in d_.keys() | w0.keys()); r[e] *= 1 - ch * C1; o = X.OA[e, j]; last = nxt - 1 if sell_prev else s
        P_ = X.Cf[e:last + (1 if sell_prev else 0), j] / o; v = 1 - n * w + w * P_.sum(1) if n else np.ones(len(P_)); r[e:e + len(v)] *= v / np.r_[1, v[:-1]]; end = P_[-1] if sell_prev and n else (np.where(X.OA[s, j] > 0, X.OA[s, j], X.Cf[s, j]) / o if n else np.zeros(0)); ve = 1 - n * w + w * end.sum()
        if not sell_prev: r[s] *= ve / (v[-1] if len(v) else 1)
        rec.append((e, n, (end - 1).mean() if n else np.nan)); 
        if sell_prev or s < nxt: r[last if sell_prev else s] *= 1 - w * end.sum() / ve * C1; w0 = {}
        else: w0 = {int(k): w * x / ve for k, x in zip(j, end)}
    return r[A0:A1] - 1, rec
cal = dt[A0:A1]; yc = np.asarray(cal.year); E_ = yc <= 2015
def met(r, k): z = r[k]; c = np.cumprod(1 + z); y = c[-1] ** (252 / len(z)) - 1; dd = (c / np.maximum.accumulate(np.r_[1, c])[1:] - 1).min(); return y, dd, y / -dd
fm = lambda x: f'{x[0]:+.1%}／{x[1]:.1%}／{x[2]:.2f}'; bd = base_days(); shift = lambda k: [t + k for t in bd]
WTy = np.array([np.bincount(np.random.default_rng(7 + i).integers(0, 20, 20), minlength=20) for i in range(3000)]) / 20
def yd(a, b): dy = np.bincount(yc - 2005, np.log1p(a) - np.log1p(b), 20); z = WTy @ dy; return f'{dy.mean() * 100:+.1f} [{np.percentile(z, 2.5) * 100:+.1f}, {np.percentile(z, 97.5) * 100:+.1f}]，勝 {(dy > 0).sum()}／20 年'
ms = sorted({(d_.year, d_.month) for d_ in dt[S0 - 5:CUTI]})
def first_wd(w, lo=12, nth=0):
    o = []
    for y, m in ms:
        q = np.nonzero((np.asarray(dt.year) == y) & (np.asarray(dt.month) == m) & (wd == w) & (dom >= lo))[0]
        if len(q) > nth: o.append(int(q[nth]))
    return o
last_td = [int(np.nonzero((np.asarray(dt.year) == y) & (np.asarray(dt.month) == m))[0][-1]) for y, m in ms if (y, m) < (2024, 11)]
R0, rec0 = run(shift(1)); WED = first_wd(2); print('週三成交日數', len(WED), '名單日 ≤10 日（營收未更新）的次數', sum(dom[e - 1] <= 10 and dom[e - 1] > 0 for e in WED), '間隔交易日', dict(zip(*np.unique(np.diff(WED), return_counts=True))))
V = {'X1 現行（10 日後第 1 個交易日的隔日開盤）': (shift(1), {}), '首個週三開盤買、下月週三換股（續抱者不賣）': (WED, {}), '首個週三開盤買、下月週三前一天收盤全賣': (WED, dict(sell_prev=True)), '首個週三開盤買、抱 20 個交易日賣': (WED, dict(hold=20)), '月底最後交易日開盤換股': (last_td, {}), '月底最後交易日開盤買、下月底前一天收盤全賣': (last_td, dict(sell_prev=True)), '次月第 1 個交易日開盤換股': ([e + 1 for e in last_td], {})}
print('\n一、你提的做法（年化／最大回撤／Calmar，2005-03～2015｜2016～2024-11）'); RR = {}
for k, (e, kw) in V.items(): r, rec = run(e, **kw); RR[k] = r; print(f'{k}：{fm(met(r, E_))}｜{fm(met(r, ~E_))}；平均檔數 {np.mean([x[1] for x in rec]):.1f}；每年 − 現行 {yd(r, R0)}')
print('\n二、同一規則換成週一～週五（首個 ≥12 日）'); 
for w in range(5): r, rec = run(first_wd(w)); a = [first_wd(w, nth=1)]; r2 = run(a[0])[0]; print(f'週{"一二三四五"[w]}：{fm(met(r, E_))}｜{fm(met(r, ~E_))}；每年 − 現行 {yd(r, R0)}　｜再晚一週的同一天 {met(r2, E_)[2]:.2f}｜{met(r2, ~E_)[2]:.2f}、年化 {met(r2, E_)[0]:+.1%}｜{met(r2, ~E_)[0]:+.1%}')
print('\n三、每個起始日全掃：換股日後第 k 個交易日開盤（k=1 現行）'); GR = []
for k in range(1, 22): r = run(shift(k))[0]; a, b = met(r, E_), met(r, ~E_); full_ = met(r, np.ones(len(r), bool)); GR.append([k, *a, *b, *full_]); print(k, fm(a), '｜', fm(b), '｜全期', fm(full_), '每年−現行', yd(r, R0))
print(json.dumps([[round(float(x), 4) for x in g] for g in GR])); G = np.array(GR); print('21 個起始日 全期年化 範圍', f'{G[:, 7].min():.1%}～{G[:, 7].max():.1%}、Calmar {G[:, 9].min():.2f}～{G[:, 9].max():.2f}；前後期年化的排名相關 {pd.Series(G[:, 1]).corr(pd.Series(G[:, 4]), method="spearman"):.2f}')
print('\n四、X1 持股報酬依星期（持有中，等權，每日 bp；開盤→收盤／前收→開盤；同日一般股票）'); hold = np.zeros((len(dt), 2)); ew = np.zeros((len(dt), 2)); ok = np.zeros(len(dt), bool)
for i, e in enumerate(shift(1)):
    if e < S0: continue
    nxt = shift(1)[i + 1] if i + 1 < len(bd) else CUTI - 1; j = lst(e - 1); j = j[X.V[e, j] & (X.OA[e, j] > 0) & ~X.LU[e, j]]
    for t in range(e, min(nxt, CUTI)):
        g = j[(X.OA[t, j] > 0) & X.V[t, j]]; u = np.nonzero(X.U[t] & X.V[t] & (X.OA[t] > 0) & (X.Cf[t - 1] > 0))[0]
        if len(g): hold[t] = (X.Cf[t, g] / X.OA[t, g] - 1).mean(), ((X.OA[t, g] / X.Cf[t - 1, g] - 1).mean() if t > e else np.nan); ew[t] = (X.Cf[t, u] / X.OA[t, u] - 1).mean(), (X.OA[t, u] / X.Cf[t - 1, u] - 1).mean(); ok[t] = True
yrs = np.asarray(dt.year); tot = np.nansum(hold, 1); te = ew.sum(1); rg = np.random.default_rng(5)
for w in range(5):
    m = ok & (wd == w); s = lambda q: tot[m & q].mean() * 1e4; se = tot[m].std() / m.sum() ** .5 * 1e4
    print(f'週{"一二三四五"[w]}（{m.sum()} 天）：X1 {tot[m].mean() * 1e4:+.0f} ± {1.96 * se:.0f}（{s(yrs <= 2015):+.0f}／{s(yrs > 2015):+.0f}）、盤中 {hold[m, 0].mean() * 1e4:+.0f}、隔夜 {np.nanmean(hold[m, 1]) * 1e4:+.0f}；一般股票 {te[m].mean() * 1e4:+.0f}（{te[m & (yrs <= 2015)].mean() * 1e4:+.0f}／{te[m & (yrs > 2015)].mean() * 1e4:+.0f}）；X1 減一般 {(tot - te)[m].mean() * 1e4:+.0f}')
print('\n五、現行版依實際成交日是星期幾分組（到下次換股的名單平均報酬）'); Q = pd.DataFrame([(wd[e], dt[e].year, x) for e, n, x in rec0 if n], columns=['w', 'y', 'x'])
for w, g in Q.groupby('w'): print(f'週{"一二三四五六日"[w]}：{len(g)} 期 平均 {g.x.mean():+.2%} ± {1.96 * g.x.std() / len(g) ** .5:.2%}（{g.x[g.y <= 2015].mean():+.2%}／{g.x[g.y > 2015].mean():+.2%}）')
print('\n六、運氣帶：每月隨機挑一天（k＝1～20）開始買，500 次'); Z = []
for _ in range(500):
    e = [t + int(rg.integers(1, 21)) for t in bd]; e = sorted(set(e)); r = run(e)[0]; Z.append([*met(r, E_), *met(r, ~E_)])
Z = np.array(Z); print('｜'.join(f'年化 5～95% {np.percentile(Z[:, c], 5):.1%}～{np.percentile(Z[:, c], 95):.1%}（中位 {np.median(Z[:, c]):.1%}）、Calmar {np.percentile(Z[:, c + 2], 5):.2f}～{np.percentile(Z[:, c + 2], 95):.2f}（中位 {np.median(Z[:, c + 2]):.2f}）' for c in (0, 3)))
print('\n七、分 4 批錯開（各 1/4 資金在 k＝1、6、11、16 換股，日報酬平均＝每日再平衡近似）'); q = np.mean([run(shift(k))[0] for k in (1, 6, 11, 16)], 0); print(fm(met(q, E_)), '｜', fm(met(q, ~E_)), '每年−現行', yd(q, R0)); q = np.mean([run(shift(k))[0] for k in (1, 3, 5, 7)], 0); print('較密 k＝1、3、5、7：', fm(met(q, E_)), '｜', fm(met(q, ~E_)), yd(q, R0))
print('\n八、週三是不是運氣：每月從「≥12 日的首個週一～週五」五天裡隨機挑一天，500 次'); D5 = [dict(((dt[e].year, dt[e].month), e) for e in first_wd(w)) for w in range(5)]; Z = []; rw = run(WED)[0]; al = np.ones(len(rw), bool)
for _ in range(500): e = sorted(D5[int(rg.integers(0, 5))].get(m, D5[2].get(m)) for m in D5[2]); r = run(e)[0]; Z.append([met(r, k)[c] for k in (E_, ~E_, al) for c in (0, 2)])
Z = np.array(Z); w_ = [met(rw, k)[c] for k in (E_, ~E_, al) for c in (0, 2)]; print('週三', [f'{x:.3f}' for x in w_], '；隨機中位', [f'{x:.3f}' for x in np.median(Z, 0)], '；百分位（前期年化、Calmar｜後期｜全期）', [f'{(Z[:, i] < w_[i]).mean():.0%}' for i in range(6)])
print('\n九、一般股票等權依星期（2005-01～2024-11 每個交易日；與指數）'); idx = np.r_[0, np.asarray(d.taiex_tr, float)[1:] / np.asarray(d.taiex_tr, float)[:-1] - 1]; T0_, T1_ = S0, CUTI; em = np.zeros(len(dt)); 
for t in range(T0_, T1_): u = np.nonzero(X.U[t - 1] & X.V[t] & (X.Cf[t - 1] > 0))[0]; em[t] = np.clip(X.Cf[t, u] / X.Cf[t - 1, u] - 1, -.11, .11).mean()
rs = np.arange(T0_, T1_); rs = rs[wd[rs] < 5]; W_ = wd[rs]
for nm, a in (('一般股票等權', em[rs]), ('大盤報酬指數', idx[rs])):
    obs = np.array([a[W_ == w].mean() for w in range(5)]) * 1e4; wkid = np.asarray((dt[rs] - pd.to_timedelta(W_, 'D')).asi8); mx = []
    o_ = np.argsort(wkid, kind='stable'); b_ = np.unique(wkid, return_inverse=True)[1]
    for _ in range(2000): key = rg.random(len(rs)); p = np.lexsort((key, b_)); aa = a[p]; mx.append([aa[W_ == w].mean() for w in range(5)])
    mx = np.array(mx) * 1e4; dv = obs - obs.mean(); yv = [np.mean([a[(W_ == 2) & (yrs[rs] == y)].mean() > a[(W_ != 2) & (yrs[rs] == y)].mean() for y in range(2005, 2025)])]
    print(nm, 'bp', {f'週{"一二三四五"[w]}': f'{obs[w]:+.0f}（{a[(W_ == w) & (yrs[rs] <= 2015)].mean() * 1e4:+.0f}／{a[(W_ == w) & (yrs[rs] > 2015)].mean() * 1e4:+.0f}）' for w in range(5)}, f'週三最高且差這麼大的機率（同週內隨機對調星期、已算五天挑一天）{(mx.max(1) - mx.mean(1) >= dv[2]).mean():.1%}；週三勝其他天平均的年數 {yv[0] * 20:.0f}／20')
print('\n十、晚買為什麼差：新名單 vs 上個月舊名單，在換股後各段的報酬（每檔平均，開盤→開盤，點）'); rows = []
for i in range(1, len(bd) - 1):
    e, n_ = bd[i] + 1, bd[i + 1] + 1
    if e < S0: continue
    a, b_ = lst(bd[i]), lst(bd[i - 1]); u = np.nonzero(X.U[bd[i]] & X.V[e] & (X.OA[e] > 0) & par)[0]; pts = [e, e + 5, e + 10, min(e + 15, n_), n_]
    for q in range(4):
        p0, p1 = pts[q], pts[q + 1]
        if p1 <= p0: continue
        g = lambda j: (lambda z: np.nanmean(z) if len(z) else np.nan)((np.where(X.OA[p1, j] > 0, X.OA[p1, j], X.Cf[p1, j]) / np.where(X.OA[p0, j] > 0, X.OA[p0, j], X.Cf[p0, j]) - 1)); rows.append((dt[e].year, q, g(a[~X.LU[e, a]]), g(b_), g(u)))
Q = pd.DataFrame(rows, columns=['y', 'q', 'new', 'old', 'all'])
for q, g in Q.groupby('q'): f = lambda c, k: (g[c] - g['all'])[k].mean() * 100; p, z = g.y <= 2015, g.y > 2015; print(f'第 {["1～5", "6～10", "11～15", "16～下次換股"][q]} 個交易日：新名單 {g.new.mean() * 100:+.2f}%（減股池 {f("new", p):+.2f}／{f("new", z):+.2f}）、舊名單 {g.old.mean() * 100:+.2f}%（減股池 {f("old", p):+.2f}／{f("old", z):+.2f}）、股池 {g["all"].mean() * 100:+.2f}%')
print('\n十一、名單固定用原換股日收盤（貼高、W%R、營收都不重算） vs 買進前一日重算'); import bisect
_l0 = lst; bs = sorted(bd)
def fixed(ex): m = {e - 1: bs[bisect.bisect_right(bs, e - 1) - 1] for e in ex}; return lambda t: _l0(m[t])
def both(ex, **kw):
    global lst
    a = run(ex, **kw); lst = fixed([e for e in ex if S0 <= e < CUTI]); b = run(ex, **kw); lst = _l0; return a, b
for nm, ex in (('首個週三換股', WED), ('月底最後交易日換股', last_td)): (a, ra), (b, rb) = both(ex); print(f'{nm}：當天重算 {fm(met(a, E_))}｜{fm(met(a, ~E_))}（{np.mean([x[1] for x in ra]):.1f} 檔）；固定原名單 {fm(met(b, E_))}｜{fm(met(b, ~E_))}（{np.mean([x[1] for x in rb]):.1f} 檔）；重算 − 固定 {yd(a, b)}；固定 − 現行 {yd(b, R0)}')
al = np.ones(len(R0), bool); O_ = []
for k in range(1, 18):
    (a, ra), (b, rb) = both(shift(k)); f = _l0; ov = np.mean([len(np.intersect1d(_l0(t + k - 1), _l0(t))) / max(len(_l0(t)), 1) for t in bd if t + k < CUTI and t >= S0]); O_.append((met(a, al)[0], met(b, al)[0])); print(k, f'重算 {met(a, E_)[0]:+.1%}｜{met(a, ~E_)[0]:+.1%} 全期 {met(a, al)[0]:+.1%}／Calmar {met(a, al)[2]:.2f}；固定 {met(b, E_)[0]:+.1%}｜{met(b, ~E_)[0]:+.1%} 全期 {met(b, al)[0]:+.1%}／{met(b, al)[2]:.2f}；重算−固定 {yd(a, b)}；原名單仍在的比例 {ov:.0%}')
O_ = np.array(O_) * 100; print('k=2～17 平均：重算 − 固定', f'{(O_[1:, 0] - O_[1:, 1]).mean():+.1f} 點；k=8～16 重算 {O_[7:16, 0].mean():.1f}% 固定 {O_[7:16, 1].mean():.1f}%')
