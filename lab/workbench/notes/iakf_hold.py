# 觀察（觀察期，奇數代碼，事件日 2005-01～2024-08）：使用者型態 v2——強 K 改用個股 IAKF 向上異常（同大盤 IAKF 250/2.2 的卡爾曼異常偵測，套在個股還原收盤），不要求 60 日新高
# 整理：之後每日收盤 ≥ 強 K 最低價、威廉 50 ≥ −50；整理 ≥ 3 日後第一次收盤 > 強 K 起最高收盤＝再創高 → 當日收盤進場（當日漲停收盤剔除）；也列隔日開盤
import sys, io, contextlib, pickle; sys.path.insert(0, '..')
from pathlib import Path
import numpy as np, pandas as pd, wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
U = wb.universe(min_amt_q=0.2); um = wb._mask(U)
C, L = d.C, d.L
g = lambda *a, **k: np.asarray(wb.f(*a, **k).a, np.float64)
WR = g('wr', n=50); r1 = g('ret', n=1)
def iakf_up(p_, smooth=250, nlook=10, thr=2.2, rej=0.05, decay=0.9):
    ratio = (2.0 / (smooth + 1)) ** 2; a = 2.0 / (nlook + 1); thr2 = thr ** 2
    up = np.zeros(len(p_), bool); started = False
    for t, p in enumerate(p_):
        if p != p: continue
        if not started:
            est, S, mS, R, calm, ev = p, 1e-4, 0.0, 1e-4, 1e-4, 1e-4; Q = 1e-4 * ratio; started = True
        pv = ev + Q; sur = p - est; cs = sur - mS; an = cs * cs / S > thr2
        mS = (1 - a) * mS + a * sur; S = (1 - a) * S + a * cs * cs
        R = rej * cs * cs + R if an else (1 - decay) * S + decay * R
        calm = (1 - decay) * S + decay * calm
        K = pv / (pv + R); est = est + K * sur; ev = (1 - K) * pv; Q = S * ratio
        up[t] = an and cs > 0
    return up
CP = Path('/home/claude/tw-screener/lab/cache/iakf_up_odd.npy')
if CP.exists(): IA = np.load(CP)
else:
    IA = np.zeros((T, N), bool)
    for j in np.nonzero(d.parity == 1)[0]: IA[:, j] = iakf_up([float(x) for x in C[:, j]])
    np.save(CP, IA)
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-15'), 'right')
lim = np.where(d.dates < pd.Timestamp('2015-06-01'), 0.065, 0.095)[:, None]; LUc = r1 >= lim
B = IA & um & (r1 > 0)
print(f'IAKF 向上異常（股池內、奇數）每檔每年約 {B[BEG:END].sum() / max(1, (um[BEG:END] & (d.parity == 1)).sum()) * 245:.1f} 次；當日漲幅中位數 {np.nanmedian(r1[B[BEG:END]]) if False else np.nanmedian(r1[BEG:END][B[BEG:END]]):.1%}')
rows = []
for j in np.nonzero((d.parity == 1) & B[BEG:END].any(0))[0]:
    nxt = 0
    for b in np.nonzero(B[:, j])[0]:
        if b < max(BEG, nxt) or b >= END: continue
        lowb = L[b, j]; hi = C[b, j]; res = None
        for t in range(b + 1, min(T, b + 61)):
            c = C[t, j]
            if not np.isfinite(c): continue
            if c < lowb or WR[t, j] > 50: res = ('失敗', t); break
            if c > hi and t - b - 1 >= 3: res = ('觸發', t); break
            hi = max(hi, c)
        if res is None: res = ('逾時', min(T - 1, b + 60))
        rows.append((b, j, res[0], res[1], res[1] - b - 1, r1[b, j])); nxt = res[1] + 1
E = pd.DataFrame(rows, columns=['b', 'j', '結果', 't', '整理天數', '強K漲幅'])
print('強 K 共', len(E), '根；', E.結果.value_counts().to_dict())
A = E[E.結果 == '觸發'].copy()
def fwd_close(h):
    X = np.full((T, N), np.nan); X[:-h] = d.Cff[h:]
    with np.errstate(all='ignore'): r = X / C - 1
    r[LUc] = np.nan; return r
for h in (5, 10, 20):
    for nm, r in (('收', fwd_close(h)), ('開', wb._fwd(h))):
        rnd = np.nanmean(np.where(um, r, np.nan), axis=1)
        A[f'{nm}{h}'] = r[A.t, A.j] - 0.0077; A[f'{nm}x{h}'] = A[f'{nm}{h}'] + 0.0077 - rnd[A.t]
A['date'] = d.dates[A.t]
def summ(g, e='收'):
    o = {'筆數': g[f'{e}20'].notna().sum()}
    for h in (5, 10, 20):
        v = g[f'{e}{h}'].dropna(); x = g[f'{e}x{h}']
        mon = pd.Series(x.to_numpy(), index=g.date).dropna().groupby(lambda z: z.to_period('M')).mean()
        o[f'{h}日勝率'] = (v > 0).mean(); o[f'{h}日超額'] = x.mean(); o[f'{h}日t'] = mon.mean() / (mon.std() / np.sqrt(len(mon))) if len(mon) > 2 else np.nan
    v = g[f'{e}20'].dropna(); o['20日中位'] = v.median(); o['20日跌>10%'] = (v <= -0.1).mean(); o['20日漲>15%'] = (v >= 0.15).mean()
    o['2005–15 20日超額'] = g[g.date <= '2015-12-31'][f'{e}x20'].mean(); o['2016–24 20日超額'] = g[g.date >= '2016-01-01'][f'{e}x20'].mean()
    return pd.Series(o)
def fmt(df):
    f = df.copy()
    for c in f.columns:
        f[c] = f[c].map(lambda x: f'{int(x)}' if c == '筆數' else (f'{x:.1f}' if c.endswith('t') else (f'{x:.0%}' if '勝率' in c else (f'{x:.1%}' if ('跌' in c or '漲' in c) else f'{x:+.2%}'))))
    return f.to_markdown()
lab = ['3–5 日', '6–10', '11–20', '21–60']; A['整理'] = pd.cut(A.整理天數, [2, 5, 10, 20, 60], labels=lab)
out = ['# 使用者型態 v2（強 K＝IAKF 向上異常，不要求 60 日新高）', f'強 K {len(E)} 根，觸發 {len(A)}（{len(A) / len(E):.0%}）']
for e, en in (('收', '再創高當日收盤進場'), ('開', '隔日開盤進場')):
    out.append(f'\n## {en}\n' + fmt(pd.concat({'全部': summ(A, e)}, axis=1).T) + '\n\n依整理天數\n' + fmt(A.groupby('整理', observed=True).apply(summ, e)))
txt = '\n'.join(out); print(txt)
OUT = Path('/home/claude/tw-screener/lab/workbench/notes/out_iakf_hold'); OUT.mkdir(exist_ok=True); (OUT / '結果.md').write_text(txt, encoding='utf-8')
A.to_pickle('/home/claude/tw-screener/lab/cache/iakf_hold.pkl')
