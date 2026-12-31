# O-223 補（看過第一段之後）：①夏普差的誤差範圍（60 日區塊、2,000 次） ②資金門檻：SP 反面（全部代碼、股票期貨 ≥50／≥10 口）裡，一口金額小的有幾檔（只數檔數與金額，不看報酬）
from pathlib import Path
import io, contextlib
SRC = Path(__file__).with_name('short_vs_cash.py').read_text(encoding='utf-8')
with contextlib.redirect_stdout(io.StringIO()): exec(SRC[:SRC.index('# 反向 ETF\nimport')])
rng = np.random.default_rng(223); N = END - st + 1
print('① 夏普差（搭配 − 同年化現金）90% 範圍、大於 0 的機率')
for (mn, n, w), (r, q) in RES.items():
    if w != .2: continue
    ix = [((rng.integers(0, N, N // 60 + 1)[:, None] + np.arange(60)) % N).ravel()[:N] for _ in range(2000)]; b = np.array([sh(r[i]) - sh(q[i]) for i in ix]); print(f'  {mn} {n} {w}：{sh(r) - sh(q):+.2f}（{np.percentile(b, 5):+.2f}～{np.percentile(b, 95):+.2f}）、>0 {(b > 0).mean():.0%}')
for mn in ('X1', '組合'):
    for a, c in (('④同質＋弱', '③同質（隨便挑）'), ('④同質＋弱', '⑤SP 反面')): b = np.array([sh(RES[mn, a, .2][0][i]) - sh(RES[mn, c, .2][0][i]) for i in ix]); print(f'  {mn} {a} − {c}：{sh(RES[mn, a, .2][0]) - sh(RES[mn, c, .2][0]):+.2f}（{np.percentile(b, 5):+.2f}～{np.percentile(b, 95):+.2f}）')
import textwrap
E = Path(__file__).resolve().parents[2] / 'exp' / 'M501.py'; t_ = E.read_text(encoding='utf-8'); __file__ = str(E); exec('import os, io, contextlib')
with contextlib.redirect_stdout(io.StringIO()): exec(textwrap.dedent(t_[t_.index("    nd = Path"):t_.index("    # 程式核對")])); D = build(np.ones(len(par), bool))
price = np.asarray(G['wb'].f('price_raw').a, float); D = D[D.G3 & (D.fv >= 10)].copy(); D['lot'] = price[D.t, D.j] * 2000 / 1e4; D['yr'] = dt[D.t].year; D = D[D.yr >= 2015]; nt = D.groupby('yr').t.nunique()
print('\n② SP 反面、有股票期貨者每月檔數（全部代碼；一口金額上限，萬元）')
for v in (50, 10):
    for cap in (999, 20, 15, 10, 7): q = D[(D.fv >= v) & (D.lot <= cap)]; c = (q.groupby('yr').size() / nt).fillna(0); full = q.groupby('t').size().reindex(D.t.unique()).fillna(0); print(f'  ≥{v} 口、一口 ≤{cap if cap < 999 else "不限"} 萬：平均 {full.mean():.1f} 檔、≥5 檔的月份 {(full >= 5).mean():.0%}；近年 ' + '、'.join(f'{y}:{c.get(y, 0):.1f}' for y in range(2020, 2025)) + f'；一口中位 {q.lot.median():.0f} 萬')
