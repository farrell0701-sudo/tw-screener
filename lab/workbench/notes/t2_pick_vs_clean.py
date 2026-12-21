# 觀察 O-102（奇數）：T2 實際選到的訊號 vs 同一天「候選池扣掉均線下彎者」（兩條都上彎）vs 同一天全部候選——同口徑 50 日，配對比較
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import engine, wb
from rank import RankSim
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); B = Base(); assert list(B.keys) == list(d.keys); dates = pd.DatetimeIndex(d.dates); C = d.C
def per_valid(fn):
    out = np.full(C.shape, np.nan)
    for j in range(C.shape[1]):
        ix = np.nonzero(np.isfinite(C[:, j]))[0]
        if len(ix) < 30: continue
        out[ix, j] = fn(pd.Series(C[ix, j])).to_numpy()
    return out
S = {(n, k): per_valid(lambda s, n=n, k=k: s.rolling(n).mean() / s.rolling(n).mean().shift(k) - 1) for n in (10, 20) for k in (1, 5)}
UPk = {k: (S[(10, k)] >= 0) & (S[(20, k)] >= 0) for k in (1, 5)}
s2 = RankSim(engine.load_spec('x1'), B); CAND = np.isfinite(np.asarray(s2.RK)); kx = {c: i for i, c in enumerate(s2.codes)}
um = wb._mask(wb.universe(min_amt_q=0.2)); F50 = wb._fwd(50); Bm = np.nanmean(np.where(um, F50, np.nan), 1)
X50 = F50 - Bm[:, None]; odd = d.parity == 1; END = pd.Timestamp('2024-08-31')
rows, seen = [], set()
for p in range(20):
    for c_, d0, d1, w, ret, hold, why, st, lk in s2.path(p)[1]:
        j = kx[c_]; t0 = dates.get_loc(d0); t = t0 - 1
        if (j, t0) in seen or d0 > END or not odd[j] or not np.isfinite(X50[t, j]): continue
        seen.add((j, t0))
        cm = CAND[t] & odd & np.isfinite(X50[t]); cm[j] = cm[j]
        r = dict(t=t, j=j, pick=X50[t, j], pick_net=F50[t, j] - .0077, ret=ret, n_all=cm.sum(), all_=np.nanmean(X50[t][cm]),
                 lt_all=np.nanmean(F50[t][cm] - .0077 <= -.2), rt_all=np.nanmean(F50[t][cm] - .0077 >= .3))
        for k in (1, 5):
            m = cm & UPk[k][t]
            r[f'n_c{k}'] = m.sum(); r[f'clean{k}'] = np.nanmean(X50[t][m]) if m.any() else np.nan
            r[f'lt_c{k}'] = np.nanmean(F50[t][m] - .0077 <= -.2) if m.any() else np.nan; r[f'rt_c{k}'] = np.nanmean(F50[t][m] - .0077 >= .3) if m.any() else np.nan
            r[f'pick_up{k}'] = bool(UPk[k][t, j])
        rows.append(r)
D = pd.DataFrame(rows); D['yr'] = dates[D.t].year; D['期'] = np.where(D.yr <= 2015, '2005–15', '2016–24')
rng = np.random.default_rng(5)
def ci(s):
    g = pd.DataFrame({'s': s, 'y': D.yr}).dropna(); ys = g.y.unique(); by = {y: g[g.y == y].s for y in ys}
    bs = [pd.concat([by[y] for y in rng.choice(ys, len(ys))]).mean() for _ in range(500)]
    return np.quantile(bs, [.025, .975])
out = [f'# O-102 T2 實際選到的訊號 vs 同日「全部候選 − 均線下彎者」（兩條都上彎）vs 同日全部候選（奇數、進場 2005～2024-08、T2 20 路徑去重 {len(D):,} 筆；同口徑：訊號日隔日開盤進、50 日、超額＝減股池等權）\n',
       f'同日候選平均 {D.n_all.mean():.0f} 檔，其中兩條都上彎（比昨天）{D.n_c1.mean():.0f} 檔、（比 5 天前）{D.n_c5.mean():.0f} 檔。\n']
tb = []
for nm, a, b in (('T2 選到 − 同日全部候選', D.pick, D.all_), ('T2 選到 − 同日均線都上彎候選（比昨天）', D.pick, D.clean1), ('T2 選到 − 同日均線都上彎候選（比 5 天前）', D.pick, D.clean5),
                 ('均線都上彎候選 − 全部候選（比昨天）', D.clean1, D.all_), ('均線都上彎候選 − 全部候選（比 5 天前）', D.clean5, D.all_)):
    s = a - b; lo, hi = ci(s)
    tb.append({'比較': nm, '差（50 日超額）': s.mean(), '區間': f'{lo:+.2%}～{hi:+.2%}', '2005–15': s[D.期 == '2005–15'].mean(), '2016–24': s[D.期 == '2016–24'].mean(), '差 > 0 的比例': (s > 0).mean()})
out.append(pd.DataFrame(tb).to_markdown(index=False, floatfmt='+.3f'))
lv = pd.DataFrame({'組': ['T2 選到', '同日全部候選', '同日都上彎候選（比昨天）', '同日都上彎候選（比 5 天前）'],
                   '50 日超額': [D.pick.mean(), D.all_.mean(), D.clean1.mean(), D.clean5.mean()],
                   '左尾 ≤−20%': [(D.pick_net <= -.2).mean(), D.lt_all.mean(), D.lt_c1.mean(), D.lt_c5.mean()],
                   '右尾 ≥+30%': [(D.pick_net >= .3).mean(), D.rt_all.mean(), D.rt_c1.mean(), D.rt_c5.mean()]})
out.append('\n## 水準\n' + lv.to_markdown(index=False, floatfmt='.3f'))
out.append(f'\n附註：T2 實際交易（原出場、扣成本）每筆淨平均 {D.ret.mean():+.2%}；選到的股票本身兩條都上彎的比例 {D.pick_up1.mean():.0%}（比昨天）／{D.pick_up5.mean():.0%}（比 5 天前）。')
for k in (1, 5):
    g = D.groupby(f'pick_up{k}').apply(lambda x: pd.Series({'筆數': len(x), '選到 − 同日都上彎候選': (x.pick - x[f'clean{k}']).mean(), '選到 − 同日全部候選': (x.pick - x.all_).mean()}))
    out.append(f'\n依選到的股票本身均線狀態（{"比昨天" if k == 1 else "比 5 天前"}；True＝兩條都上彎）\n' + g.to_markdown(floatfmt='+.3f'))
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_T2選股vs乾淨候選.md', 'w').write(txt)
