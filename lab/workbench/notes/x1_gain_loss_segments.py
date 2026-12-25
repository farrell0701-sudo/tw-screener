# 觀察 O-144：X1 主候選（x_dh5）的回撤與獲利發生在哪些時段、哪種市場狀態（使用者提問；純描述、不改規則）
# 口徑同 M-426：E1b、滑價 0.30%、100 路徑平均日報酬、全部代碼、2005-01～2026-11-13（2025 年起對本策略早已用過：L-182、M-426、M-481）；2026-11-14 以後不看
# 獲利／虧損占比用對數報酬相加（可加總）；市場狀態一律用前一日收盤判斷
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from M426 import episodes
B = Base(); d = pd.DatetimeIndex(B.dates); s = full.FullSim(engine.load_spec('x_dh5'), B); c = LAB / 'cache/M426/xdh5_full.pkl'
if c.exists(): r = pd.read_pickle(c)
else: r = E.path_mean(s.run(100, seed_base=1000, end='2026-11-13')['paths']); c.parent.mkdir(parents=True, exist_ok=True); r.to_pickle(c)
r = r.reindex(d).loc['2005-01-01':'2026-11-13'].fillna(0); ix = r.index; TR = pd.Series(np.asarray(B.get('TAIEX_TR'), float) if False else B.P['index']['TAIEX_TR'].reindex(d).ffill().to_numpy(), d); m = TR.pct_change().reindex(ix); P = pd.Series(np.asarray(B.get('TAIEX_P'), float), d)
nav = (1 + r).cumprod(); lr = np.log1p(r); tot = lr.sum(); print(f'{ix[0].date()}～{ix[-1].date()}：累計 {nav.iloc[-1]:.0f} 倍、年化 {nav.iloc[-1] ** (252 / len(r)) - 1:.1%}（路徑平均、樣本內，偏高）、最大回撤 {(nav / nav.cummax() - 1).min():.1%}；大盤 {np.prod(1 + m.fillna(0)):.1f} 倍')
chg = lambda x, a, b: x.loc[b] / x.loc[a] - 1; tn = TR.reindex(ix); ep, dd = episodes(r); n = lambda a, b: ix.get_loc(b) - ix.get_loc(a)
print('\n一、回撤 ≥10% 的段'); R = []
for a, t, v, q in ep: R.append(dict(前高=a.date(), 谷底=t.date(), 回復=v.date() if v is not None else '未回復', 深度=f'{q:.1%}', 跌多久=n(a, t), 回本多久=n(t, v) if v is not None else f'已 {n(t, ix[-1])}', 大盤同期=f'{chg(tn, a, t):+.1%}', 最差20日=f'{((nav / nav.shift(20) - 1).loc[a:t].min()):.1%}'))
print(pd.DataFrame(R).to_string(index=False))
print('\n二、兩段回撤之間的獲利段（谷底 → 下一個前高）'); G = []; pts = [(ix[0], None)] + [(t, q) for _, t, _, q in ep]; ends = [a for a, *_ in ep] + [ix[-1]]
for (a, _), b in zip(pts, ends):
    if b > a: G.append(dict(起=a.date(), 迄=b.date(), 天數=n(a, b), 漲幅=chg(nav, a, b), 大盤=chg(tn, a, b), 占全部獲利=np.log(nav.loc[b] / nav.loc[a]) / tot))
g = pd.DataFrame(G).sort_values('漲幅', ascending=False); print(g.assign(漲幅=g.漲幅.map('{:+.0%}'.format), 大盤=g.大盤.map('{:+.0%}'.format), 占全部獲利=g.占全部獲利.map('{:.0%}'.format)).head(12).to_string(index=False))
ph = pd.Series('創高或小回檔', ix)
for a, t, v, q in ep: ph.loc[(ix > a) & (ix <= t)] = '下跌段'; ph.loc[(ix > t) & (ix <= (v if v is not None else ix[-1]))] = '回本段'
z = pd.DataFrame({'lr': lr, 'm': np.log1p(m.fillna(0)), 'r': r}); tb = lambda k: pd.DataFrame({'天數占比': z.groupby(k).size() / len(z), 'X1 年化': z.groupby(k).r.mean() * 252, '大盤年化': m.fillna(0).groupby(k).mean() * 252, '占全部獲利': z.groupby(k).lr.sum() / tot}).map('{:.0%}'.format).to_string()
print('\n三、三種階段'); print(tb(ph.to_numpy()))
print('\n四、市場狀態（前一日）'); ma = P.rolling(200).mean(); up = (P > ma).shift(1).reindex(ix).astype(bool); off = (P / P.rolling(250).max() - 1).shift(1).reindex(ix); print(tb(np.where(up, '200 日線上', '200 日線下'))); print(tb(pd.cut(off, [-1, -.2, -.1, -.03, 0.01], labels=['1 離高 >20%', '2 離高 10～20%', '3 離高 3～10%', '4 離高 ≤3%']).astype(str).to_numpy()))
print('\n五、當月大盤漲跌（同期，描述用）'); mo = ix.to_period('M'); X = (1 + r).groupby(mo).prod() - 1; M = (1 + m.fillna(0)).groupby(mo).prod() - 1; k = pd.cut(M, [-1, -.05, -.02, .02, .05, 1], labels=['跌>5%', '跌 2～5%', '±2%', '漲 2～5%', '漲>5%']); L = np.log1p(X)
for e0, w in (('2005–15', X.index.year <= 2015), ('2016–24', (X.index.year > 2015) & (X.index.year <= 2024)), ('2025–26/11', X.index.year > 2024), ('全期', X.index.year > 0)): print(e0, '；'.join(f'{l} {int(((k == l) & w).sum())} 月 X1 {X[(k == l) & w].mean() * 100:+.1f}/大盤 {M[(k == l) & w].mean() * 100:+.1f}（占獲利 {L[(k == l) & w].sum() / L[w].sum():.0%}）' for l in k.cat.categories if ((k == l) & w).sum()))
so = L.sort_values(ascending=False); print(f'\n六、集中度：{len(L)} 個月，最好 10% 的月份（{len(L) // 10} 個）占獲利 {so.iloc[:len(L) // 10].sum() / tot:.0%}、最好 20% {so.iloc[:len(L) // 5].sum() / tot:.0%}；賺錢月 {(X > 0).mean():.0%}；最好 8 個月', '、'.join(f'{a} {X[a]:+.0%}' for a in so.index[:8]), '；最差 8 個月', '、'.join(f'{a} {X[a]:+.0%}' for a in so.index[::-1][:8]))
Y = pd.DataFrame({'X1': (1 + r).groupby(ix.year).prod() - 1, '大盤': (1 + m.fillna(0)).groupby(ix.year).prod() - 1, '年內最大回撤': [(lambda q: (q / q.cummax() - 1).min())((1 + r[ix.year == y]).cumprod()) for y in sorted(set(ix.year))]}); print('\n七、逐年 %'); print((Y * 100).round(0).astype(int).T.to_string())
print('\n八、換股後第幾天（全期 bp／日；2016 起）'); rd = np.array([ix.get_loc(d[t]) for t in s.rd if ix[0] <= d[t] <= ix[-1]]); pos = np.arange(len(ix)); w = np.searchsorted(rd, pos, 'left') - 1; age = np.where(w >= 0, pos - rd[np.maximum(w, 0)], 99)
for a, b in ((1, 5), (6, 10), (11, 15), (16, 25)): q = (age >= a) & (age <= b); q2 = q & (ix.year >= 2016); print(f'第 {a}～{b} 日：X1 {r[q].mean() * 1e4:+.0f}（2016 起 {r[q2].mean() * 1e4:+.0f}）、大盤 {m[q].mean() * 1e4:+.0f}（{m[q2].mean() * 1e4:+.0f}）、占獲利 {lr[q].sum() / tot:.0%}；回撤下跌段的虧損占比 {lr[q & (ph == "下跌段").to_numpy()].sum() / lr[(ph == "下跌段").to_numpy()].sum():.0%}')
print(f'\n目前：{ix[-1].date()} 離前高 {dd.iloc[-1]:.1%}')
q = nav.resample('QE').last(); print('CHART', json.dumps(dict(x=[f'{i.year}Q{i.quarter}' for i in q.index], dd=[round(float(v) * 100, 1) for v in dd.resample('QE').min()], xr=[round(float(v) * 100, 1) for v in nav.resample('QE').last().pct_change().fillna(nav.resample('QE').last().iloc[0] - 1)])))
print('\n九、換股後各段：每期累計報酬的平均（看過第八項後補；按期抽樣 95%；2005–15／2016–24／2025–26）'); cy = np.where(w >= 0, w, -1); rg = np.random.default_rng(1); dom = ix.day
for a, b in ((1, 5), (6, 10), (11, 15), (16, 25)):
    q = (age >= a) & (age <= b) & (cy >= 0); A = pd.DataFrame({'x': lr[q].groupby(cy[q]).sum(), 'm': np.log1p(m.fillna(0))[q].groupby(cy[q]).sum()}); A['y'] = [ix[rd[i]].year for i in A.index]; f = lambda v: (lambda z: f'{v.mean() * 100:+.2f}（{np.percentile(z, 2.5) * 100:+.2f}～{np.percentile(z, 97.5) * 100:+.2f}）')(rg.choice(v.to_numpy(), (4000, len(v))).mean(1)); e = lambda v: '／'.join(f'{v[k].mean() * 100:+.2f}' for k in (A.y <= 2015, (A.y > 2015) & (A.y <= 2024), A.y > 2024)); s5 = A.x.sort_values()
    print(f'第 {a}～{b} 日（日曆 {int(np.percentile(dom[q], 25))}～{int(np.percentile(dom[q], 75))} 號為主）：X1 {f(A.x)}；{e(A.x)}｜大盤 {f(A.m)}；{e(A.m)}｜X1 − 大盤 {f(A.x - A.m)}；{e(A.x - A.m)}｜為正 {(A.x > 0).mean():.0%}、去掉最好 10 期 {s5.iloc[:-10].mean() * 100:+.2f}')
