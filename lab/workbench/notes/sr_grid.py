# 觀察（奇數）：SR 突破事件（M-468 四道閘門版）在價差×波動二維格的 50 日超額；階梯內 SR 事件 vs 階梯內隨機日；突破後是否還在階梯
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import wb
from M468 import events
from L301_mask import flags
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
dd = wb._d(); B = Base(); d = pd.DatetimeIndex(B.dates); assert list(B.keys) == list(dd.keys)
T, N = len(d), B.N; odd = dd.parity == 1
cache = LAB / 'cache' / 'M468' / 'ev2.npz'
if cache.exists(): E = dict(np.load(cache))
else:
    E = events(B, d); cache.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(cache, **E)
O, H, L, C, tr, atr, vol, vma, WB, nb, TOP = (E[k] for k in ('O', 'H', 'L', 'C', 'tr', 'atr', 'vol', 'vma', 'WB', 'nb', 'top'))
with np.errstate(all='ignore'):
    volr = vol / vma
    g1 = (C > O) & ((C - np.maximum(O, TOP)) / np.maximum(C - O, 1e-9) >= 0.32)
    g2 = tr >= 1.02 * atr; g3 = ~(vol > 0) | (volr >= 1.10); g4 = WB >= 0
X = (nb > 0); EV = X & g1 & g2 & g3 & g4                       # X＝所有向上穿越；EV＝四道全過
# 20 日內同檔重複剔除
rep = pd.DataFrame(EV.astype(np.int8)).rolling(20, min_periods=1).sum().shift(1).fillna(0).to_numpy() > 0
EVn = EV & ~rep
stair, A_, C95, C90, _ = flags()
Cc = dd.C
e12 = pd.DataFrame(Cc).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(Cc).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(Cc).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SI = np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26])
um = wb._mask(wb.universe(min_amt_q=0.2))
F50 = wb._fwd(50)
ok = um & np.isfinite(F50) & np.isfinite(SP) & np.isfinite(AP)
bm = np.nanmean(np.where(ok, F50, np.nan), axis=1, keepdims=True); XS = F50 - bm
tmask = (d >= '2005-02-01') & (d <= '2024-08-31')
base = ok & odd[None, :] & tmask[:, None]
cell = SI * 5 + AI
def agg(m):
    x = XS[m]; r = F50[m]; c = cell[m]
    n = np.bincount(c, minlength=40); s = np.bincount(c, weights=x, minlength=40); lt = np.bincount(c, weights=(r <= -0.2).astype(float), minlength=40)
    return n, s, lt
nB, sB, ltB = agg(base); nE, sE, ltE = agg(base & EVn); nX, sX, ltX = agg(base & X & ~rep)
labS = ['<−10', '−10~0', '0~5', '5~10', '10~20', '20~30', '30~50', '≥50']; labA = ['V1 <1.8', 'V2 1.8~2.5', 'V3 2.5~3.24', 'V4 3.24~4.26', 'V5 ≥4.26']
def grid(v): return v.reshape(8, 5)
with np.errstate(all='ignore'):
    mE = grid(sE / nE); mB = grid(sB / nB); inc = mE - mB; lE = grid(ltE / nE); lB = grid(ltB / nB)
NE = grid(nE)
out = ['# SR 突破（四道閘門、同檔 20 日去重）在價差×波動格的 50 日超額（奇數、2005-02～2024-08；超額＝減同日股池平均；股池＝工作台成交額 ≥20% 分位）\n']
def tab(a, fmt):
    df = pd.DataFrame(a, index=labS, columns=labA); return df.to_markdown(floatfmt=fmt)
out += ['## SR 事件 50 日超額', tab(mE, '+.3f'), '\n## 同格全部股票日（基準）', tab(mB, '+.3f'), '\n## 增量＝SR − 同格基準', tab(inc, '+.3f'),
        '\n## SR 事件數', tab(NE, '.0f'), '\n## 50 日左尾（≤−20%）SR／基準', tab(lE, '.3f'), tab(lB, '.3f')]
tot = lambda n, s: s.sum() / n.sum()
out.append(f"\n全體：SR {int(nE.sum()):,} 筆、50 日超額 {tot(nE, sE):+.2%}、左尾 {ltE.sum() / nE.sum():.1%}；所有向上穿越（不看閘門）{int(nX.sum()):,} 筆 {tot(nX, sX):+.2%}；全部股票日 {tot(nB, sB):+.2%}、左尾 {ltB.sum() / nB.sum():.1%}")
# 階梯內：SR vs 隨機（全部階梯股票日）
st = base & stair
for nm, m in (('階梯內全部股票日（＝隨機日）', st), ('階梯內 SR 事件', st & EVn), ('階梯內 所有向上穿越', st & X & ~rep)):
    x = XS[m]; r = F50[m]
    out.append(f'- {nm}：{m.sum():,} 筆、50 日超額 {np.nanmean(x):+.2%}、左尾 {np.mean(r <= -0.2):.1%}、右尾（≥+30%）{np.mean(r >= 0.3):.1%}')
# 分期
for a, b in (('2005-02-01', '2015-12-31'), ('2016-01-01', '2024-08-31')):
    tm = (d >= a) & (d <= b)
    m1 = st & tm[:, None]; m2 = m1 & EVn
    out.append(f'  - {a[:4]}–{b[:4]}：階梯隨機 {np.nanmean(XS[m1]):+.2%}（左尾 {np.mean(F50[m1] <= -.2):.1%}）vs 階梯 SR {np.nanmean(XS[m2]):+.2%}（{np.mean(F50[m2] <= -.2):.1%}，{m2.sum()} 筆）')
# 突破後是否還在階梯
ti, tj = np.nonzero(st & EVn)
for k in (1, 5, 20):
    v = [stair[min(T - 1, i + k), j] for i, j in zip(ti, tj)]; out.append(f'- 階梯內 SR 後第 {k} 日仍在階梯：{np.mean(v):.0%}')
ti2, tj2 = np.nonzero(st)
samp = np.random.default_rng(0).choice(len(ti2), min(200000, len(ti2)), replace=False)
for k in (1, 5, 20):
    v = [stair[min(T - 1, ti2[s] + k), tj2[s]] for s in samp]; out.append(f'  （對照：階梯內隨機日第 {k} 日仍在 {np.mean(v):.0%}）')
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_SR二維格.md', 'w').write(txt)
# ---- 圖 ----
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9})
fig, ax = plt.subplots(1, 3, figsize=(17, 5.6))
STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}
for a, M_, ttl, lim in ((ax[0], mE * 100, 'SR 事件 50 日超額（%）', 12), (ax[1], mB * 100, '同格全部股票日 50 日超額（%，基準）', 12), (ax[2], inc * 100, '增量＝SR − 同格基準（點）', 8)):
    Mm = np.where(NE >= 30, M_, np.nan) if a is not ax[1] else M_
    im = a.imshow(Mm[::-1], cmap='RdBu', norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
    for i in range(8):
        for j in range(5):
            v = Mm[i, j]; s = '' if np.isnan(v) else f'{v:+.1f}'
            if a is not ax[1] and NE[i, j] >= 30: s += f'\n({NE[i, j]})'
            a.text(j, 7 - i, s, ha='center', va='center', fontsize=7.5, color='black')
            if (i, j) in STAIR: a.add_patch(plt.Rectangle((j - .5, 7 - i - .5), 1, 1, fill=False, ec='#222', lw=2))
    a.set_xticks(range(5), labA, fontsize=7.5); a.set_yticks(range(8), labS[::-1]); a.set_xlabel('ATR%（20 日）'); a.set_ylabel('價差 %（EMA12−EMA200）÷EMA200')
    a.set_title(ttl, loc='left'); plt.colorbar(im, ax=a, fraction=.04)
fig.suptitle('SR 突破（四道閘門）× 價差×波動座標｜奇數 2005-02～2024-08｜粗框＝階梯｜事件 <30 筆的格不顯示', x=.01, ha='left')
fig.tight_layout(); fig.savefig(LAB / 'workbench/notes/out_send/fig38_SR二維格.png', dpi=140)
