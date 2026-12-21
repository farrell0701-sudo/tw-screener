# 觀察 O-098（奇數）：布林通道上下軌同時上升／同時下降（及開口、收口）依標準差（σ20÷MA20）分組；與階梯的重疊與差距
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
import wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); um = wb._mask(wb.universe(min_amt_q=0.2)); dates = pd.DatetimeIndex(d.dates)
C = d.C
def roll_valid(fn):
    out = np.full(C.shape, np.nan)
    for j in range(C.shape[1]):
        ix = np.nonzero(np.isfinite(C[:, j]))[0]
        if len(ix) < 30: continue
        out[ix, j] = fn(pd.Series(C[ix, j])).to_numpy()
    return out
MA = roll_valid(lambda s: s.rolling(20).mean()); SD = roll_valid(lambda s: s.rolling(20).std(ddof=0))
UP, LO = MA + 2 * SD, MA - 2 * SD
def lag(a, k):
    out = np.full(a.shape, np.nan)
    for j in range(a.shape[1]):
        ix = np.nonzero(np.isfinite(a[:, j]))[0]
        if len(ix) > k: out[ix[k:], j] = a[ix[:-k], j]
    return out
SDP = SD / MA * 100
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SI = np.digitize(np.nan_to_num(SP, nan=-99), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP, nan=99), [1.80, 2.50, 3.24, 4.26])
STAIR = np.zeros(C.shape, bool)
for a, b in {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}: STAIR |= (SI == a) & (AI == b)
F50 = wb._fwd(50); Bm = np.nanmean(np.where(um, F50, np.nan), 1)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M')
out = ['# O-098 布林上下軌同時上升／下降 × 標準差（σ20÷MA20）分組（奇數、每月第一個交易日、2005-01～2024-08、隔日開盤、50 日；超額＝減股池等權；左尾 ≤−20%、右尾 ≥+30%）\n',
       '狀態：比較今天與 k 日前的上下軌。同時上升＝上軌、下軌都比 k 日前高；同時下降＝都比較低；開口＝上升下降各一（上升者為上軌）；收口＝上軌降、下軌升。\n']
for k in (5, 1):
    U0, L0 = lag(UP, k), lag(LO, k)
    rows = []
    for t in idx:
        m = (d.parity == 1) & um[t] & np.isfinite(SDP[t]) & np.isfinite(U0[t]) & np.isfinite(L0[t]) & np.isfinite(F50[t])
        js = np.nonzero(m)[0]
        uu, ll = UP[t, js] > U0[t, js], LO[t, js] > L0[t, js]
        st = np.select([uu & ll, ~uu & ~ll, uu & ~ll], ['同時上升', '同時下降', '開口'], '收口')
        for j, s in zip(js, st):
            rows.append((t, j, s, SDP[t, j], STAIR[t, j], SP[t, j], F50[t, j] - Bm[t], F50[t, j] - .0077))
    D = pd.DataFrame(rows, columns=['t', 'j', 'st', 'sdp', 'stair', 'sp', 'x50', 'r50'])
    D['yr'] = dates[D.t].year; D['期'] = np.where(D.yr <= 2015, '2005–15', '2016–24')
    D['ltail'] = (D.r50 <= -.2).astype(float); D['rtail'] = (D.r50 >= .3).astype(float)
    cuts = D.sdp.quantile([.2, .4, .6, .8]).to_numpy()
    D['σ'] = pd.cut(D.sdp, [-1, *cuts, 1e9], labels=[f'S{i}' for i in range(1, 6)])
    out.append(f'\n# k＝{k} 日（{len(D):,} 筆；σ% 五分位切點 ' + '／'.join(f'{c:.2f}' for c in cuts) + '%）')
    g = D.groupby('st').agg(筆數=('x50', 'size'), 占比=('x50', lambda s: len(s) / len(D)), 超額=('x50', 'mean'), 左尾=('ltail', 'mean'), 右尾=('rtail', 'mean'), σ中位=('sdp', 'median'), 價差中位=('sp', 'median'), 在階梯=('stair', 'mean'))
    out.append('\n## 狀態整體\n' + g.reindex(['同時上升', '開口', '收口', '同時下降']).to_markdown(floatfmt='.3f'))
    for val, nm in (('x50', '50 日超額'), ('ltail', '左尾'), ('rtail', '右尾')):
        pv = D.pivot_table(index='st', columns='σ', values=val, aggfunc='mean', observed=True).reindex(['同時上升', '開口', '收口', '同時下降'])
        pv['全部'] = D.groupby('st')[val].mean()
        out.append(f'\n## {nm}：狀態 × σ 五分位（S1 最低波動）\n' + pv.to_markdown(floatfmt='+.3f' if val == 'x50' else '.3f'))
    n = D.pivot_table(index='st', columns='σ', values='x50', aggfunc='size', observed=True).reindex(['同時上升', '開口', '收口', '同時下降'])
    out.append('\n筆數\n' + n.to_markdown())
    # 同時上升 − 同時下降，每個 σ 組，兩期
    rr = []
    for s, g2 in D.groupby('σ', observed=True):
        a, b = g2[g2.st == '同時上升'], g2[g2.st == '同時下降']
        rr.append({'σ': s, '上升−下降': a.x50.mean() - b.x50.mean(), '2005–15': a[a.期 == '2005–15'].x50.mean() - b[b.期 == '2005–15'].x50.mean(),
                   '2016–24': a[a.期 == '2016–24'].x50.mean() - b[b.期 == '2016–24'].x50.mean(), '上升 左尾': a.ltail.mean(), '下降 左尾': b.ltail.mean()})
    out.append('\n## 同時上升 − 同時下降（每個 σ 組；兩期）\n' + pd.DataFrame(rr).to_markdown(index=False, floatfmt='+.3f'))
    # 與階梯
    up = D[D.st == '同時上升']
    rr = []
    for s, g2 in up.groupby('σ', observed=True):
        a, b = g2[g2.stair], g2[~g2.stair]
        rr.append({'σ': s, '筆數': len(g2), '在階梯占比': g2.stair.mean(), '階梯內 超額': a.x50.mean(), '階梯外 超額': b.x50.mean(), '階梯內 左尾': a.ltail.mean(), '階梯外 左尾': b.ltail.mean()})
    st_all = D[D.stair]
    out.append(f'\n## 同時上升 × 階梯（階梯共 {len(st_all):,} 筆，其中同時上升 {(st_all.st == "同時上升").mean():.0%}；階梯整體超額 {st_all.x50.mean():+.2%}、左尾 {st_all.ltail.mean():.1%}）\n' + pd.DataFrame(rr).to_markdown(index=False, floatfmt='.3f'))
    sa = D[D.stair].groupby('st').agg(筆數=('x50', 'size'), 超額=('x50', 'mean'), 左尾=('ltail', 'mean'), 右尾=('rtail', 'mean'))
    out.append('\n階梯內依布林狀態：\n' + sa.reindex(['同時上升', '開口', '收口', '同時下降']).to_markdown(floatfmt='.3f'))
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_布林同向.md', 'w').write(txt)
