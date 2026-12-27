# 觀察 O-172：SP 股與 X1 營收池（U 內 R4 前 10%）的長相、尾部、逐年對照（使用者提問：差異與優缺點；純描述，無判準）
# 奇數；2007～2024-11-24、排除 2013～2014；名單同 O-166；每月取名單中位數再跨月平均；報酬減同日奇數股池
from pathlib import Path
s0 = Path(__file__).with_name('sp_hold_curve.py').read_text(encoding='utf-8'); exec(s0[:s0.index("def path(a, s, h=H)")]); P = lambda v: f'{v * 100:+.1f}'
F_ = {'過去一年漲幅': f_('ret', n=250), '60 日漲幅': f_('ret', n=60), '離一年高': DH, '波動 ATR%': f_('atrp', n=20), '日成交額（億）': f_('amt', n=20) / 1e8}; ind = np.asarray(d.industry, dtype=object); el = np.array([('電' in str(x)) or ('半導體' in str(x)) or ('光電' in str(x)) or ('通信' in str(x)) for x in ind]); pr, rt = [], []
for i in L:
    a = A2[i]; k = max([q for q in range(len(qi)) if dls[q] <= dt[a]], default=-1); mv = S12[i] / np.exp(LS[i]); u = L[i]['U'][1]
    for c in ('SP', 'X1池', 'U'):
        s = L[i][c][0]
        if len(s) < 3: continue
        r = dict(c=c, y=dt[a].year, i=i, n=len(s), 單月年增=np.nanmedian(y1[i, s]), 近12月營收成長=np.nanmedian(S12[i, s] / S12[i - 12, s] - 1), 市值億=np.nanmedian(mv[s]) / 1e8, 股價營收比=np.nanmedian(np.exp(-LS[i, s])), 近4季虧損=np.nanmean(np.where(np.isfinite(NT[k, s]), NT[k, s] <= 0, np.nan)) if k >= 0 else np.nan, 電子占比=el[s].mean()); r.update({n: np.nanmedian(v[a, s]) for n, v in F_.items()}); pr.append(r)
    for h in (50, 250):
        if a + 1 + h >= T: continue
        z = pd.Series(op(a + 1 + h, u) / op(a + 1, u) - 1, u); e = z - z.mean()
        for c in ('SP', 'X1池', 'U'): s = L[i][c][1]; rt.append(pd.DataFrame(dict(c=c, h=h, y=dt[a].year, i=i, r=z.reindex(s).to_numpy(), e=e.reindex(s).to_numpy())))
D = pd.DataFrame(pr); g = D.groupby('c').mean(numeric_only=True).T; print(g[['SP', 'X1池', 'U']].drop(['y', 'i']).round(3).to_string()); R = pd.concat(rt)
for h in (50, 250):
    for c in ('SP', 'X1池', 'U'): q = R[(R.h == h) & (R.c == c)].dropna(); lo, hi, big = (-.2, .2, .5) if h == 50 else (-.3, .5, 1.); cut = q.e.quantile(.99); print(f'  {h} 日 {c}：平均贏股池 {P(q.groupby("i").e.mean().mean())}、去掉最高 1% {P(q[q.e < cut].groupby("i").e.mean().mean())}、中位 {P(q.e.median())}、贏股池比率 {(q.e > 0).mean():.0%}；大跌 {(q.r <= lo).mean():.1%}、大漲 {(q.r >= hi).mean():.1%}、更大漲 {(q.r >= big).mean():.1%}；標準差 {q.r.std() * 100:.0f}')
y_ = R[(R.h == 50)].groupby(['c', 'y', 'i']).e.mean().groupby(['c', 'y']).mean().unstack(0); print('逐年 50 日贏股池（SP／X1池）：' + '、'.join(f'{y}:{P(r.SP)}／{P(r["X1池"])}' for y, r in y_.iterrows())); print(f'  贏股池的年度：SP {(y_.SP > 0).sum()}／{len(y_)}、X1池 {(y_["X1池"] > 0).sum()}／{len(y_)}；SP 勝 X1池 {(y_.SP > y_["X1池"]).sum()}／{len(y_)}；年度相關 {y_.SP.corr(y_["X1池"]):.2f}')
