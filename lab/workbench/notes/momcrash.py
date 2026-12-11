# 觀察（觀察期，奇數代碼，2005-01～2024-08）：動能崩盤月，階梯 vs X1 主候選（x_dh5）vs T_ld 前 10% vs 股池等權 vs 加權報酬指數
import sys, io, contextlib; from pathlib import Path
import numpy as np, pandas as pd
LAB = Path('/home/claude/tw-screener/lab')
sys.path[:0] = [str(LAB / 'workbench')] + [str(LAB / p) for p in ('kit', 'core', 'exp', 'data')]
import wb
from data import Base
import engine, full
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N; dates = d.dates
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C; Cf = pd.DataFrame(C).ffill().to_numpy(); TL = np.asarray(wb.f('tld').a, np.float64)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
odd = d.parity == 1
def band(sp, ap):
    sb = np.digitize(sp, [10, 20, 30, 50]); vb = np.digitize(ap, [1.80, 2.50, 3.24, 4.26])      # sb: 0:<10,1:10–20,2:20–30,3:30–50,4:50+；vb: 0:V1…4:V5
    return ((sb == 1) & (vb <= 1)) | ((sb == 2) & (vb == 1)) | ((sb == 3) & ((vb == 1) | (vb == 2)))
NOUT = {}
def path(sel_by_t, rebal, K=1, nm=None):
    """每段 [a, b]：a 日收盤買入、b 日收盤賣出；每檔 1／max(n,K)，不足留現金；回傳日報酬（收盤口徑、未扣成本）"""
    r = pd.Series(np.nan, index=dates); ns = []
    for a, b in zip(rebal[:-1], rebal[1:]):
        js = sel_by_t(a); ns.append((dates[a], len(js)))
        if len(js) == 0: r.iloc[a + 1:b + 1] = 0.0; continue
        w = 1 / max(len(js), K); V = (1 - w * len(js)) + w * np.nansum(Cf[a:b + 1, js] / Cf[a, js], axis=1); r.iloc[a + 1:b + 1] = V[1:] / V[:-1] - 1
    if nm: NOUT[nm] = pd.Series(dict(ns))
    return r
mrb = list(wb._sample_idx('2005-01-01', '2024-09-30', 'M'))
P = {}
P['階梯（奇數）'] = path(lambda a: np.nonzero(um[a] & odd & band(SP[a], AP[a]) & np.isfinite(Cf[a]))[0], mrb, K=15, nm='階梯（奇數）')
def topT(a):
    m = um[a] & np.isfinite(TL[a]); q = np.nanquantile(TL[a, m], 0.9); return np.nonzero(m & odd & (TL[a] >= q))[0]
P['T_ld 前 10%（奇數）'] = path(topT, mrb)
P['股池等權（奇數）'] = path(lambda a: np.nonzero(um[a] & odd & np.isfinite(Cf[a]))[0], mrb)
# 動能 WML：12−1 月報酬前 10% − 後 10%（全股池，月初形成）
def mom(a): return Cf[a - 21] / Cf[a - 250] - 1 if a >= 250 else np.full(N, np.nan)
def win(a):
    m = um[a] & np.isfinite(mom(a)) & np.isfinite(Cf[a]); q = np.nanquantile(mom(a)[m], 0.9); return np.nonzero(m & (mom(a) >= q))[0]
def los(a):
    m = um[a] & np.isfinite(mom(a)) & np.isfinite(Cf[a]); q = np.nanquantile(mom(a)[m], 0.1); return np.nonzero(m & (mom(a) <= q))[0]
rw, rl = path(win, mrb), path(los, mrb); P['動能贏家 − 輸家（WML）'] = rw - rl
# X1 主候選 x_dh5：自己的換股日，奇數
B = Base(); xs = full.FullSim(engine.load_spec('x_dh5'), B)
ti = pd.Series(np.arange(T), index=dates); xrd = [int(ti[pd.Timestamp(B.dates[t])]) for t in xs.rd if pd.Timestamp('2005-01-01') <= pd.Timestamp(B.dates[t]) <= pd.Timestamp('2024-09-30')]
Xl = {int(ti[pd.Timestamp(B.dates[t])]): np.array(xs.lists(t)) for t in xs.rd if pd.Timestamp('2005-01-01') <= pd.Timestamp(B.dates[t]) <= pd.Timestamp('2024-09-30')}
def xsel(a):
    js = Xl.get(a, np.array([], int)); js = js[odd[js]] if len(js) else js; return js
P['X1 主候選 x_dh5（奇數）'] = path(xsel, xrd, K=5, nm='X1 主候選 x_dh5（奇數）')
tr_ = pd.Series(d.taiex_tr, index=dates); P['加權報酬指數'] = tr_.pct_change()
DR = pd.DataFrame(P).loc['2005-02-01':'2024-08-31'].fillna(0)
M = (1 + DR).resample('ME').prod() - 1
M = M.loc['2005-02':'2024-08']
crash = M['動能贏家 − 輸家（WML）'] <= M['動能贏家 − 輸家（WML）'].quantile(0.1)
cols = ['階梯（奇數）', 'X1 主候選 x_dh5（奇數）', 'T_ld 前 10%（奇數）', '股池等權（奇數）', '加權報酬指數', '動能贏家 − 輸家（WML）']
def summ(S):
    o = pd.DataFrame({'平均月報酬': S[cols].mean(), '中位': S[cols].median(), '最差月': S[cols].min()})
    o['減股池等權'] = S[cols].sub(S['股池等權（奇數）'], axis=0).mean(); return o
beta = {c: np.polyfit(M['動能贏家 − 輸家（WML）'], M[c], 1)[0] for c in cols[:-1]}
corr = M[cols].corr().loc[cols[:-1], '動能贏家 − 輸家（WML）']
L_ = [f'# 動能崩盤月比較（WML 最差 10%＝{crash.sum()} 個月；月報酬、收盤口徑、未扣成本；奇數代碼）\n',
      '## 崩盤月\n' + summ(M[crash]).to_markdown(floatfmt='.4f'), '\n## 其他月\n' + summ(M[~crash]).to_markdown(floatfmt='.4f'),
      '\n## 對 WML 的 beta 與相關（全部月份）\n' + pd.DataFrame({'beta': beta, '相關': corr}).to_markdown(floatfmt='.3f'),
      '\n## 崩盤月明細\n' + M[crash][cols].to_markdown(floatfmt='.3f')]
expo = {k: (v.clip(upper=K_) / K_).resample('ME').last() for (k, v), K_ in zip(NOUT.items(), (15, 5))}
L_.append('\n## 持股比例（崩盤月平均／其他月平均）\n' + '\n'.join(f"- {k}：{e.reindex(M.index, method='ffill')[crash.values].mean():.0%}／{e.reindex(M.index, method='ffill')[~crash.values].mean():.0%}（月均檔數 {NOUT[k].mean():.1f}）" for k, e in expo.items()))
eq = (1 + M[cols[:-1]]).cumprod(); dd = (eq / eq.cummax() - 1).min()
L_.append('\n## 全期最大回撤（月資料）\n' + dd.to_frame('最大回撤').to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt); Path('out_tld6/結果_動能崩盤.md').write_text(txt, encoding='utf-8'); M.to_pickle(LAB / 'cache/momcrash_M.pkl')
BLUE, ORANGE, GRAY, INK, INK2, GREEN = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666', '#2a9d8f'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig = plt.figure(figsize=(14, 8.5)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
a = fig.add_subplot(gs[0, 0]); S = M[crash]; x = np.arange(len(S)); w = .2
cc = {'階梯（奇數）': BLUE, 'X1 主候選 x_dh5（奇數）': GREEN, 'T_ld 前 10%（奇數）': ORANGE, '股池等權（奇數）': GRAY}
for k, (c, col) in enumerate(cc.items()): a.bar(x + (k - 1.5) * w, S[c] * 100, w * .92, color=col, label=c)
a.plot(x, S['動能贏家 − 輸家（WML）'] * 100, 'k_', ms=12, mew=2, label='WML')
a.set_xticks(x, [i.strftime('%Y-%m') for i in S.index], rotation=60, fontsize=7); a.axhline(0, color=INK2, lw=.8); a.set_title('動能崩盤月（WML 最差 10%）各組合月報酬（%）'); a.legend(frameon=False, fontsize=7, ncol=2)
a = fig.add_subplot(gs[0, 1]); sm = summ(S).loc[list(cc)]; sn = summ(M[~crash]).loc[list(cc)]; xx = np.arange(4)
a.bar(xx - .2, sm['平均月報酬'] * 100, .38, color=[cc[c] for c in cc], label='崩盤月'); a.bar(xx + .2, sn['平均月報酬'] * 100, .38, color=[cc[c] for c in cc], alpha=.4, label='其他月')
for xi, v in zip(xx - .2, sm['平均月報酬'] * 100): a.text(xi, v + (.1 if v >= 0 else -.1), f'{v:+.1f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=8, color=INK)
for xi, v in zip(xx + .2, sn['平均月報酬'] * 100): a.text(xi, v + .1, f'{v:+.1f}', ha='center', fontsize=8, color=INK2)
a.set_xticks(xx, [c.replace('（奇數）', '') for c in cc], fontsize=8); a.axhline(0, color=INK2, lw=.8); a.set_title('平均月報酬（%）：崩盤月（深色）vs 其他月（淺色）'); a.legend(frameon=False, fontsize=7.5)
a = fig.add_subplot(gs[1, :])
for c, col in list(cc.items()) + [('加權報酬指數', '#7a52c7')]: a.plot(eq.index, eq[c], color=col, lw=1.6 if c != '股池等權（奇數）' else 1.2, label=c)
for t_ in S.index: a.axvspan(t_ - pd.offsets.MonthBegin(1), t_, color='#f9c7ad', alpha=.6, lw=0)
a.set_yscale('log'); a.legend(frameon=False, fontsize=7.5, ncol=5, loc='upper left'); a.set_title('淨值（對數；橘底＝動能崩盤月）'); a.grid(color='#f0f0f0', lw=.6)
fig.suptitle('動能崩盤時：價差％×波動％ 階梯 vs X1 主候選 vs T_ld 前 10%｜奇數代碼、每月換股、名額不足留現金（階梯 15、X 5）、收盤口徑、未扣成本', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig('out_tld6/圖7_動能崩盤.png', dpi=140)
