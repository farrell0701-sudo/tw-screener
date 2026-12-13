import numpy as np, pandas as pd, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
E = pd.read_pickle('/home/claude/tw-screener/lab/cache/trend_path.pkl'); P = pd.read_pickle('/home/claude/tw-screener/lab/cache/trend_path_paths.pkl')
SB = [-999, -10, 0, 5, 10, 20, 30, 50, 999]; SL = ['<−10', '−10~0', '0~5', '5~10', '10~20', '20~30', '30~50', '50+']
AB = [0, 1.80, 2.50, 3.24, 4.26, 99]; AL = ['V1', 'V2', 'V3', 'V4', 'V5']
STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}  # (價差帶 idx, 波動 idx)
def cell(sp, ap): return np.digitize(sp, SB[1:-1]), np.digitize(ap, AB[1:-1])
E['組'] = pd.cut(E.事件到高, [-1, .2, .5, 1, 99], labels=['G1 <20%', 'G2 20~50%', 'G3 50~100%', 'G4 ≥100%'])
E['低在邊界'] = E.低到事件日 >= 245
G = list(E.組.cat.categories); out = []
out.append(f'# T_ld≥6 趨勢的座標路徑（奇數、後見之明、事件 2005-01～2023-11，{len(E)} 段）\n')
out.append(f'低點落在 250 日窗口邊界（≥245 日前）：{E.低在邊界.mean():.0%}——這些段的真正起點更早。\n')
out.append(E.groupby('組', observed=True).agg(段數=('t', 'size'), 低到事件=('低到事件', 'median'), 事件到高=('事件到高', 'median'), 低到事件日=('低到事件日', 'median'), 事件到高日=('事件到高日', 'median'),
                                          起點價差=('sp_s', 'median'), 起點ATR=('ap_s', 'median'), 事件價差=('sp_t', 'median'), 事件ATR=('ap_t', 'median'), 高點價差=('sp_e', 'median'), 高點ATR=('ap_e', 'median')).to_markdown(floatfmt='.2f'))
# 每段：階梯天數占比（事件前／後）、首次進階梯時點、高點所在格、事件所在格
st = []
for (_, r), (sp, ap) in zip(E.iterrows(), P):
    si, ai = cell(sp, ap); ok = np.isfinite(sp) & np.isfinite(ap); ins = np.array([(a, b) in STAIR for a, b in zip(si, ai)]) & ok
    k = r.t - r.s; pre, post = ins[:k + 1], ins[k:]
    fi = np.argmax(ins) if ins.any() else -1
    hiV = ai[-1]; hiS = si[-1]
    st.append(dict(前階梯比=pre[ok[:k + 1]].mean() if ok[:k + 1].any() else np.nan, 後階梯比=post[ok[k:]].mean() if ok[k:].any() else np.nan,
                   曾進階梯=ins.any(), 首進時點=fi / max(len(ins) - 1, 1) if fi >= 0 else np.nan, 事件時在階梯=ins[k], 高點在階梯=ins[-1],
                   高點V=AL[hiV], 高點S=SL[hiS], 事件V=AL[ai[k]], 事件S=SL[si[k]],
                   後V5比=(ai[k:] == 4)[ok[k:]].mean(), 後V1V2比=(ai[k:] <= 1)[ok[k:]].mean(), 前V1V2比=(ai[:k + 1] <= 1)[ok[:k + 1]].mean()))
S = pd.DataFrame(st); E = pd.concat([E, S], axis=1)
out.append('\n## 各組：階梯停留、波動分布（後見之明）\n' + E.groupby('組', observed=True).agg(曾進階梯=('曾進階梯', 'mean'), 事件前階梯天數比=('前階梯比', 'mean'), 事件後階梯天數比=('後階梯比', 'mean'),
     首進階梯時點=('首進時點', 'median'), 事件時在階梯=('事件時在階梯', 'mean'), 高點在階梯=('高點在階梯', 'mean'), 事件前V1V2天數比=('前V1V2比', 'mean'), 事件後V1V2天數比=('後V1V2比', 'mean'), 事件後V5天數比=('後V5比', 'mean')).to_markdown(floatfmt='.2f'))
for col in ('事件V', '高點V'):
    out.append(f'\n## {col}（列＝組，比例）\n' + pd.crosstab(E.組, E[col], normalize='index').to_markdown(floatfmt='.2f'))
out.append('\n## 高點價差帶（比例）\n' + pd.crosstab(E.組, E.高點S, normalize='index')[[c for c in SL if c in set(E.高點S)]].to_markdown(floatfmt='.2f'))
# 事件時座標 → 事件到高（事前可知的部分，只描述）
E['事件格'] = E.事件S + '/' + E.事件V
tb = E.groupby(['事件S', '事件V'], observed=True).agg(段數=('t', 'size'), 事件到高中位=('事件到高', 'median'), G4比=('組', lambda s: (s == 'G4 ≥100%').mean()), G1比=('組', lambda s: (s == 'G1 <20%').mean())).reset_index()
out.append('\n## 事件當天所在格 → 之後走勢（事件當天的位置是事前可知；段數 ≥ 40）\n' + tb[tb.段數 >= 40].to_markdown(index=False, floatfmt='.2f'))
out.append('\n## 兩段時期（事件到高中位、G4 比）\n' + E.assign(期=np.where(E.date < '2016-01-01', '2005–15', '2016–23')).groupby(['期', '組'], observed=True).size().unstack().to_markdown())
txt = '\n'.join(out); print(txt); os.makedirs('out_trend_path', exist_ok=True); open('out_trend_path/結果.md', 'w').write(txt)
E.to_pickle('/home/claude/tw-screener/lab/cache/trend_path_E.pkl')
# ---------- 圖 ----------
INK, INK2 = '#222222', '#666666'; COL = ['#9c9c9c', '#f2b134', '#2ca58d', '#257de0']
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 8.5, 'axes.titlesize': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2})
fig, ax = plt.subplots(2, 2, figsize=(14, 10))
# (a) 座標平面上的中位路徑（時間標準化：低點 0 → 高點 1）
a = ax[0, 0]; K = 21
def sy(v): return np.sign(v) * np.log1p(np.abs(v) / 5)  # 價差軸壓縮
for (lo_, hi_) in [(a_, b_) for a_, b_ in STAIR]:
    pass
for si_, ai_ in STAIR:
    x0, x1 = AB[ai_], min(AB[ai_ + 1], 7); y0, y1 = sy(SB[si_]), sy(min(SB[si_ + 1], 120))
    a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color='#e8f0fb', zorder=0))
for v in AB[1:-1]: a.axvline(v, color='#dddddd', lw=.7, zorder=0)
for v in SB[1:-1]: a.axhline(sy(v), color='#dddddd', lw=.7, zorder=0)
for g, c in zip(G, COL):
    idx = np.nonzero((E.組 == g).to_numpy())[0]; M = np.full((len(idx), K, 2), np.nan); EV = []
    for n, i in enumerate(idx):
        sp, ap = P[i]; L = len(sp); xs = np.linspace(0, L - 1, K)
        M[n, :, 0] = np.interp(xs, np.arange(L), np.nan_to_num(sp, nan=np.nanmean(sp))); M[n, :, 1] = np.interp(xs, np.arange(L), np.nan_to_num(ap, nan=np.nanmean(ap)))
        EV.append((E.t.iloc[i] - E.s.iloc[i]) / max(L - 1, 1))
    md = np.median(M, axis=0); a.plot(md[:, 1], sy(md[:, 0]), '-', color=c, lw=2.2, label=f'{g}（{len(idx)} 段）')
    a.plot(md[0, 1], sy(md[0, 0]), 'o', color=c, ms=7, mfc='white', mew=2); a.plot(md[-1, 1], sy(md[-1, 0]), '^', color=c, ms=9)
    ke = int(round(np.median(EV) * (K - 1))); a.plot(md[ke, 1], sy(md[ke, 0]), 's', color=c, ms=7)
a.set_xlim(1.2, 6); yt = [-20, -10, 0, 5, 10, 20, 30, 50, 100]; a.set_yticks([sy(v) for v in yt]); a.set_yticklabels([f'{v}%' for v in yt])
a.set_xlabel('ATR％（20 日）'); a.set_ylabel('價差％（EMA12−EMA200）'); a.legend(frameon=False, fontsize=8, loc='upper right', title='分組＝事件後到最高點的漲幅', title_fontsize=8)
a.set_title('中位路徑（○ 250 日低點 → ■ T_ld 首次 ≥6 → ▲ 之後 250 日高點；淺藍＝階梯）')
# (b)(c) 以事件日為 0 的價差、ATR 時間剖面
for a, k_, nm in ((ax[0, 1], 0, '價差％'), (ax[1, 0], 1, 'ATR％')):
    R = np.arange(-250, 251)
    for g, c in zip(G, COL):
        idx = np.nonzero((E.組 == g).to_numpy())[0]; M = np.full((len(idx), len(R)), np.nan)
        for n, i in enumerate(idx):
            v = P[i][k_]; off = E.t.iloc[i] - E.s.iloc[i]; pos = np.arange(len(v)) - off; m = (pos >= -250) & (pos <= 250); M[n, pos[m] + 250] = v[m]
        cntv = np.isfinite(M).sum(0); md = np.where(cntv >= 0.3 * len(idx), np.nanmedian(M, 0), np.nan); a.plot(R, md, color=c, lw=2, label=g)
    a.axvline(0, color=INK2, lw=.8, ls='--'); a.set_xlabel('相對事件日（交易日；只畫該日仍在段內的股票，至少 30%）'); a.set_title(f'{nm} 時間剖面（中位數）'); a.legend(frameon=False, fontsize=8); a.grid(color='#f0f0f0', lw=.6)
    if k_ == 1:
        for v in AB[1:-1]: a.axhline(v, color='#dddddd', lw=.7)
# (d) 事件後各組在各波動段的天數比
a = ax[1, 1]; W_ = 0.2
for n, (g, c) in enumerate(zip(G, COL)):
    vals = []
    for i in np.nonzero((E.組 == g).to_numpy())[0]:
        sp, ap = P[i]; k = E.t.iloc[i] - E.s.iloc[i]; v = ap[k:]; v = v[np.isfinite(v)]; vals.append(np.bincount(np.digitize(v, AB[1:-1]), minlength=5) / max(len(v), 1))
    m = np.mean(vals, 0); a.bar(np.arange(5) + (n - 1.5) * W_, m * 100, W_ * .9, color=c, label=g)
a.set_xticks(range(5)); a.set_xticklabels([f'{l}\n{lo}~{hi}%' for l, lo, hi in zip(AL, ['0', '1.80', '2.50', '3.24', '4.26'], ['1.80', '2.50', '3.24', '4.26', ''])])
a.set_ylabel('事件後到高點的天數占比（%）'); a.set_title('事件後到高點：待在哪個波動段'); a.legend(frameon=False, fontsize=8)
fig.suptitle(f'T_ld 曾 ≥6 的趨勢：從 250 日低點到之後 250 日高點的座標移動（後見之明，只描述）｜奇數代碼、事件 2005-01～2023-11、{len(E)} 段', fontsize=11, x=.01, ha='left', color=INK)
fig.text(.01, .005, '事件＝T_ld 從 ≤2 回升後首次 ≥6；起點＝事件前 250 日最低收盤；終點＝事件後 250 日最高收盤；同一檔下一段須在上一段高點之後。路徑時間標準化（起點 0、高點 1）後取中位。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, .02, 1, .96)); fig.savefig('out_trend_path/fig_trend_path.png', dpi=140)
