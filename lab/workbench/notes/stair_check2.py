import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C
D, B, M = pd.read_pickle('/home/claude/tw-screener/lab/cache/div_more.pkl')
out = []
# ① 直線度：彎的形狀
S = D[D.位置.isin(['階梯內', '階梯 20~30% V2'])].copy(); f = []
for t, j in zip(S.t, S.j):
    c = C[t - 59:t + 1, j]; lc = np.log(c); x = np.arange(60); ok = np.isfinite(lc)
    r2 = np.corrcoef(x[ok], lc[ok])[0, 1] ** 2 if ok.sum() > 40 else np.nan
    slope = np.polyfit(x[ok], lc[ok], 1)[0] * 60 if ok.sum() > 40 else np.nan
    f.append((r2, slope, c[-1] / c[0] - 1, c[29] / c[0] - 1, c[-1] / c[29] - 1, np.nanmin(c) / c[0] - 1, int(np.nanargmin(c)), np.nanmin(c / np.fmax.accumulate(np.nan_to_num(c, nan=0)) - 1)))
S[['R2', '斜率60', '60日漲幅', '前30日漲幅', '後30日漲幅', '期間最低相對起點', '最低點在第幾日', '最大回撤']] = f
S['組'] = np.where(S.背離 == '無 ≥0.95', '無背離', '有背離'); S['直線'] = pd.qcut(S.R2, 3, labels=['彎', '中', '直'])
cols = ['R2', '60日漲幅', '前30日漲幅', '後30日漲幅', '期間最低相對起點', '最低點在第幾日', '最大回撤', 'r20']
tb = S.groupby(['組', '直線'], observed=True)[cols].median(); tb['筆數'] = S.groupby(['組', '直線'], observed=True).size()
tb['60日超額'] = S.groupby(['組', '直線'], observed=True).x60.mean(); tb['左尾'] = S.groupby(['組', '直線'], observed=True).r60.apply(lambda s: (s <= -.2).mean())
tb['2005–15'] = S[S.期 == '2005–15'].groupby(['組', '直線'], observed=True).x60.mean(); tb['2016–24'] = S[S.期 == '2016–24'].groupby(['組', '直線'], observed=True).x60.mean()
out.append(f'# ① 階梯內創高事件：直線度三分位（切點 R² {S.R2.quantile(1/3):.2f}／{S.R2.quantile(2/3):.2f}）的形狀（中位數）\n' + tb.to_markdown(floatfmt='.3f'))
# 彎的類型：V 型（最低點在中段且回落深）vs 橫盤後急拉（前30日平、後30日大漲）
w = S[(S.組 == '無背離') & (S.直線 == '彎')].copy()
w['型'] = np.select([(w.前30日漲幅 < .03) & (w.後30日漲幅 > .08), w.期間最低相對起點 < -.05], ['橫盤後急拉', '先跌再拉（V 型）'], '其他')
out.append('\n## 無背離×彎：形狀分類\n' + w.groupby('型').agg(筆數=('x60', 'size'), 超額=('x60', 'mean'), 左尾=('r60', lambda s: (s <= -.2).mean()), 二十日漲幅=('r20', 'median')).to_markdown(floatfmt='.3f'))
# ② 第 7 分位：20 分位、時期、年區塊抽樣
R = []
for t, g in M[M.位置 == '階梯'].groupby('t'):
    if len(g) < 8: continue
    g = g.copy(); g['pct'] = g.r20.rank(pct=True); R.append(g)
R = pd.concat(R); R['十分位'] = np.ceil(R.pct * 10).clip(1, 10).astype(int); R['二十分位'] = np.ceil(R.pct * 20).clip(1, 20).astype(int)
out.append('\n# ② 階梯內 20 日漲幅：二十分位 60 日超額（看第 7 分位＝13、14 是否一致）\n' + R.groupby('二十分位').agg(筆數=('x60', 'size'), 超額=('x60', 'mean'), 左尾=('r60', lambda s: (s <= -.2).mean())).T.to_markdown(floatfmt='.3f'))
yr = R.date.dt.year; ys = np.unique(yr); rng = np.random.default_rng(1)
def dif(sub): return sub[sub.十分位 == 7].x60.mean() - sub[sub.十分位.isin([5, 6, 8, 9])].x60.mean()
by = {y: R[yr == y] for y in ys}; bs = [dif(pd.concat([by[y] for y in rng.choice(ys, len(ys))])) for _ in range(1000)]
peryear = pd.Series({y: dif(by[y]) for y in ys})
out.append(f'\n第 7 分位 − 鄰近（5、6、8、9）：{dif(R):+.2%}，年區塊 95% {np.quantile(bs, .025):+.2%}～{np.quantile(bs, .975):+.2%}；勝出年份 {(peryear > 0).mean():.0%}（{len(peryear)} 年）；兩期 {dif(R[R.期 == "2005–15"]):+.2%}／{dif(R[R.期 == "2016–24"]):+.2%}')
out.append(f'若拿掉貢獻最大的 3 年：{dif(R[~yr.isin(peryear.nlargest(3).index)]):+.2%}（拿掉 {list(peryear.nlargest(3).index)}）')
# 十個分位中「最高的那一格」比鄰近高多少，在隨機排序下有多常出現
def maxgap(sub, key):
    m = sub.groupby(key).x60.mean(); i = m.idxmax(); nb = [k for k in (i - 2, i - 1, i + 1, i + 2) if k in m.index]
    return m[i] - m[nb].mean()
null = []
for _ in range(300):
    Z = R.copy(); Z['rk'] = Z.groupby('t').x60.transform(lambda s: rng.permutation(len(s))) if False else 0
    Z['十分位'] = Z.groupby('t').pct.transform(lambda s: rng.permutation(s.to_numpy())); Z['十分位'] = np.ceil(Z.十分位 * 10).clip(1, 10).astype(int)
    null.append(maxgap(Z, '十分位'))
out.append(f'隨機打亂分位時，「最高格比鄰近 4 格高」的幅度：中位 {np.median(null):+.2%}，95 百分位 {np.quantile(null, .95):+.2%}；實際第 7 分位 {maxgap(R, "十分位"):+.2%}')
# ③ 階梯外／全體：20 日漲幅排序 2016 前後
def rankstudy(Mx, name):
    rows = []
    for t, g in Mx.groupby('t'):
        if len(g) < 8: continue
        g = g.copy(); g['pct'] = g.r20.rank(pct=True); rows.append(g)
    X = pd.concat(rows); X['top'] = X.pct > .75; X['十分位'] = np.ceil(X.pct * 10).clip(1, 10).astype(int)
    mo = X.groupby(['t', 'top']).x60.mean().unstack(); dd = mo[True] - mo[False]; y = d.dates[mo.index].year
    res = []
    for p, m in (('2005–15', y < 2016), ('2016–24', y >= 2016), ('全期', y > 0)):
        z = dd[m]; yy = y[m]; u = np.unique(yy); bb = [pd.concat([z[yy == q] for q in rng.choice(u, len(u))]).mean() for _ in range(1000)]
        res.append((name, p, len(z), z.mean(), (z > 0).mean(), np.quantile(bb, .025), np.quantile(bb, .975)))
    dec = X.assign(期=np.where(X.date < '2016-01-01', '2005–15', '2016–24')).pivot_table(index='十分位', columns='期', values='x60', aggfunc='mean')
    return res, dec
allres = []
for nm, Mx in (('階梯', M[M.位置 == '階梯']), ('階梯外', M[M.位置 == '其他']), ('全體', M)):
    r, dec = rankstudy(Mx, nm); allres += r; out.append(f'\n## ③ {nm}：十分位 60 日超額（兩期）\n' + dec.to_markdown(floatfmt='.3f'))
out.insert(len(out) - 3, '\n# ③ 20 日漲幅排序：前 25% − 後 75%（每月差，年區塊 95%）\n' + pd.DataFrame(allres, columns=['範圍', '期', '月數', '平均差', '勝出月份', '下界', '上界']).to_markdown(index=False, floatfmt='.4f'))
txt = '\n'.join(out); print(txt); open('out_div/結果_檢查2.md', 'w').write(txt)
