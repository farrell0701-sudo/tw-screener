# 觀察 O-089（奇數）：M-185 ③「創新高後 10 日內爆量收黑、連 k 日收盤跌破其低點 → 出場」套到 T2、X1 主候選的實際持倉；另加長黑（實體 ≥ 1 ATR）版本、出一半版本
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import engine, wb
from rank import RankSim
from M469 import adj_ohlc
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
dd = wb._d(); B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); assert list(B.keys) == list(dd.keys)
odd = dd.parity == 1; END = pd.Timestamp('2024-08-31'); CAP = int(np.searchsorted(d, pd.Timestamp('2024-11-24'), 'right')) - 1
O, H, L, C, tr, atr, V = adj_ohlc(B)
Of = pd.DataFrame(O).ffill().to_numpy()
AM = dd.AMT.astype(np.float64)
q95 = pd.DataFrame(AM).rolling(120, min_periods=60).quantile(0.95).shift(1).to_numpy()
pc = pd.DataFrame(C).ffill().shift(1).to_numpy()
down = C < pc
VOLB = down & (AM >= q95)                                   # ③ 原定義：收跌＋爆量
LONGB = (O - C >= atr) & (C < O)                            # 長黑：收黑且實體 ≥ 1 ATR
SIG = {'③爆量收跌': VOLB, '長黑(實體≥1ATR)': LONGB, '爆量長黑(兩者)': VOLB & LONGB}
COST = 0.0077


def trigger(j, t0, t1, bar, k):
    """t0 進場日（開盤買）、t1 原出場日（開盤賣）。回傳新出場日（開盤）或 None。"""
    hi = -np.inf; h = None; b = None; cnt = 0
    for t in range(t0, t1):
        c = C[t, j]
        if not np.isfinite(c): continue
        if b is not None:
            cnt = cnt + 1 if c < L[b, j] else 0
            if cnt >= k: return t + 1 if t + 1 < t1 else None
        if c > hi: hi = c; h = t; continue
        if b is None and h is not None and t - h <= 10 and bar[t, j]: b = t; cnt = 0
    return None


def evaluate(trades, nm, dayret):
    """trades: list of (j, t0, t1)。dayret：該策略每持有日平均淨報酬（用於估算名額替代）。"""
    base = np.array([Of[t1, j] / Of[t0, j] - 1 - COST for j, t0, t1 in trades])
    hold = np.array([t1 - t0 for j, t0, t1 in trades])
    out = [f'\n## {nm}（{len(trades):,} 筆；現行每筆淨平均 {base.mean():+.2%}、中位 {np.median(base):+.2%}、勝率 {(base > 0).mean():.0%}、右尾≥+30% {(base >= .3).mean():.1%}、左尾≤−15% {(base <= -.15).mean():.1%}、持有 {hold.mean():.0f} 日）']
    rows = []
    for sn, bar in SIG.items():
        for k in (1, 2, 3):
            new = base.copy(); half = base.copy(); trig = np.zeros(len(trades), bool); saved = np.zeros(len(trades)); at = np.full(len(trades), np.nan)
            for i, (j, t0, t1) in enumerate(trades):
                x = trigger(j, t0, t1, bar, k)
                if x is None: continue
                trig[i] = True; r = Of[x, j] / Of[t0, j] - 1 - COST; new[i] = r; half[i] = (r + base[i]) / 2; saved[i] = t1 - x; at[i] = Of[x, j] / Of[t0, j] - 1
            rep = new + saved * dayret
            rows.append(dict(訊號=sn, k=k, 觸發率=trig.mean(), 被觸發者原本淨=base[trig].mean(), 被觸發者原本中位=np.median(base[trig]) if trig.any() else np.nan,
                             被觸發者新淨=new[trig].mean(), 觸發時已賺_中位=np.nanmedian(at), 準確率_原本會虧=(base[trig] <= 0).mean(),
                             全體平均差=new.mean() - base.mean(), 全體中位差=np.median(new) - np.median(base), 勝率差=(new > 0).mean() - (base > 0).mean(),
                             右尾差=(new >= .3).mean() - (base >= .3).mean(), 左尾差=(new <= -.15).mean() - (base <= -.15).mean(),
                             出一半_平均差=half.mean() - base.mean(), 含名額替代_平均差=rep.mean() - base.mean(), 省下日數=saved[trig].mean() if trig.any() else 0))
    tb = pd.DataFrame(rows).set_index(['訊號', 'k'])
    out.append(tb.to_markdown(floatfmt='+.3f'))
    # 兩期（k=2 主）
    return out, tb


res = ['# O-089 K 棒出場套到 T2、X1 主候選實際持倉（奇數、進場 2005-01～2024-08；開盤進出；淨＝扣來回 0.77%；「含名額替代」＝提早出場省下的天數 × 該策略每持有日平均淨報酬）']
# T2
s = RankSim(engine.load_spec('x1'), B); kx = {c: i for i, c in enumerate(s.codes)}; seen = set(); T2 = []
for p in range(20):
    _, trs, _ = s.path(p)
    for c_, d0, d1, w, ret, hold, why, st, lk in trs:
        j = kx[c_]; t0 = d.get_loc(d0); t1 = d.get_loc(d1)
        if (j, t0) in seen or d0 > END or not odd[j] or why in ('期末未平倉',): continue
        seen.add((j, t0)); T2.append((j, t0, t1))
b2 = np.array([Of[t1, j] / Of[t0, j] - 1 - COST for j, t0, t1 in T2]); h2 = np.array([t1 - t0 for j, t0, t1 in T2])
o, tb2 = evaluate(T2, 'T2（6 檔、4×ATR 移動停損）', b2.sum() / h2.sum()); res += o
# X1
X = pd.read_pickle(LAB / 'cache/x1_mfe.pkl'); X1 = [(int(r.j), int(r.e), int(min(r.e + r.M_h, CAP))) for r in X.itertuples()]
o, tbx = evaluate(X1, 'X1 主候選（每月換股；月中出場的錢留現金到下次換股＝名額替代報酬 0）', 0.0); res += o
# 兩期拆（③ k=2、長黑 k=2）
for nm, TR in (('T2', T2), ('X1', X1)):
    for per, f in (('2005–15', lambda t: d[t].year <= 2015), ('2016–24', lambda t: d[t].year >= 2016)):
        sub = [x for x in TR if f(x[1])]
        o, tb = evaluate(sub, f'{nm}｜{per}', (b2.sum() / h2.sum()) if nm == 'T2' else 0.0)
        res.append(f'\n### {nm} {per}（{len(sub):,} 筆）：k＝2 摘要\n' + tb.xs(2, level='k')[['觸發率', '準確率_原本會虧', '全體平均差', '全體中位差', '勝率差', '右尾差', '左尾差', '出一半_平均差', '含名額替代_平均差']].to_markdown(floatfmt='+.3f'))
txt = '\n'.join(res); print(txt); open(LAB / 'workbench/notes/out_regime/結果_K棒出場.md', 'w').write(txt)
