# 觀察：大盤急漲月能否事前辨識；辨識出的狀態下 T2 落後多少（含現金）
import sys, io, contextlib, os
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab'); sys.path.insert(0, '..')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from data import Base
import engine
from rank import RankSim
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; T, N = C.shape; um = wb._mask(wb.universe(min_amt_q=0.2)); dates = pd.DatetimeIndex(d.dates)
B = Base()
tx = pd.Series(d.taiex_tr, index=dates)
# T2：20 條路徑日報酬平均、持股比例（全部代碼；狀態判斷不涉選股）
s = RankSim(engine.load_spec('x1'), B); rs, es = [], []
for p in range(20):
    ser, _, ex = s.path(p, seed_base=1000); rs.append(ser); es.append(ex)
t2r = pd.concat(rs, axis=1).fillna(0).mean(1).reindex(dates).fillna(0); t2e = pd.concat(es, axis=1).mean(1).reindex(dates).ffill()
# 狀態（月初，只用前一日以前資訊）
Cf = pd.DataFrame(C).ffill(); ma50 = Cf.rolling(50, min_periods=40).mean().to_numpy()
br = pd.Series(np.nanmean(np.where(um, C > ma50, np.nan), 1), index=dates)
st = pd.DataFrame({'dd250': tx / tx.rolling(250).max() - 1, 'd200': tx / tx.rolling(200).mean() - 1, 'br': br, 'dbr': br - br.shift(20), 'r1m': tx / tx.shift(21) - 1}).shift(1)
mi = [t for t in wb._sample_idx('2005-02-01', '2024-08-31', 'M')]
rows = []
for a, b in zip(mi[:-1], mi[1:]):
    sl = slice(dates[a], dates[b - 1])
    rows.append(dict(date=dates[a], **st.iloc[a].to_dict(), mkt=tx.iloc[b - 1] / tx.iloc[a - 1] - 1, t2=(1 + t2r.loc[sl]).prod() - 1, expo=t2e.iloc[a - 1]))
M = pd.DataFrame(rows).set_index('date'); M['hot'] = M.mkt >= M.mkt.quantile(.9); M['gap'] = M.t2 - M.mkt
MM = pd.read_pickle(LAB / 'cache/strat_ind_MM.pkl'); h = MM[MM.策略 == 'T2'].copy(); h['ym'] = h.ym.astype(str)
M['hold_lag'] = pd.Series((h.s - h.u).to_numpy(), index=h.ym.to_numpy()).reindex(M.index.strftime('%Y-%m')).to_numpy()   # 奇數持股 − 股池
# 事前條件（固定 5 種，不再調）
R = {'全部月份': np.ones(len(M), bool),
     '指數距 250 日高 ≤ −20%': M.dd250 <= -.20,
     '指數距 250 日高 ≤ −15%': M.dd250 <= -.15,
     '200 日線下 且 廣度 20 日上升 ≥ 15 點': (M.d200 < 0) & (M.dbr >= .15),
     '廣度 ≤ 25%（超跌）': M.br <= .25,
     '前月大盤 ≤ −8%': M.r1m <= -.08}
o = []
for k, m in R.items():
    m = np.asarray(m, bool); X = M[m]
    o.append(dict(條件=k, 月數=m.sum(), 急漲月數=int(X.hot.sum()), 急漲占比=X.hot.mean(), 抓到急漲比例=X.hot.sum() / M.hot.sum(), 下月大盤=X.mkt.mean(), 下月T2=X.t2.mean(), T2減大盤=X.gap.mean(), T2持股比例=X.expo.mean(), 持股減股池奇數=X.hold_lag.mean()))
O = pd.DataFrame(o)
out = ['# 大盤急漲月能否事前辨識（2005-02～2024-08 月；急漲＝月報酬前 10%；T2＝20 路徑平均、全部代碼、含現金；持股減股池＝O-077 奇數持股）\n', O.to_markdown(index=False, floatfmt='.3f')]
out.append('\n## 急漲月明細\n' + M[M.hot][['mkt', 't2', 'gap', 'expo', 'hold_lag', 'dd250', 'd200', 'br', 'dbr', 'r1m']].to_markdown(floatfmt='.3f'))
# 份量：若急漲月 T2 改成跟大盤一樣（不可能的上限），年化增加
yrs = len(M) / 12; up = M[M.hot].gap.clip(upper=0).sum() / yrs
out.append(f'\n份量上限：急漲月 T2 落後合計 {M[M.hot].gap.sum():+.1%}（{M.hot.sum()} 個月），平均每年 {M[M.hot].gap.sum() / yrs:+.2%}；只算落後的月份 {up:+.2%}／年（T2 單獨；合併版 ×0.6）')
for k in list(R)[1:]:
    m = np.asarray(R[k], bool); out.append(f'- 若「{k}」當月 T2 全換大盤：T2 每年 {(-M[m].gap).sum() / yrs:+.2%}（正＝換大盤較好）')
txt = '\n'.join(out); print(txt); open('out_regime/結果_急漲月事前.md', 'w').write(txt)
for k in ('指數距 250 日高 ≤ −20%', '指數距 250 日高 ≤ −15%'):
    X = M[np.asarray(R[k], bool)][['mkt', 't2', 'gap', 'expo', 'dd250', 'd200']]
    print(f'\n## {k} 逐月\n' + X.to_markdown(floatfmt='.3f')); open('out_regime/結果_急漲月事前.md', 'a').write(f'\n## {k} 逐月\n' + X.to_markdown(floatfmt='.3f'))
    # 換大盤後的累積路徑最差：該狀態月份累積大盤報酬的最差連續
    eq = (1 + X.mkt).cumprod(); print('狀態月份大盤連乘最大回撤', f'{(eq / eq.cummax() - 1).min():.1%}', '最差單月', f'{X.mkt.min():.1%}', '正月比例', f'{(X.mkt > 0).mean():.0%}')
