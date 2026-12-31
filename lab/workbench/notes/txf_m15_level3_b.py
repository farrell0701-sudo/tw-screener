"""O-219 補（看過主結果後加，標明事後）：①假線只用往內 4 條（往外的線碰不到，原設計有誤）②把 3天-甲／乙 策略的毛獲利平均拿掉、只留形狀與成本，避險效果還剩多少 ③策略獲利集中度 ④圖"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from txf_m15_level3 import prep, ev, cse, LAB
rng = np.random.default_rng(2191); F = pd.read_pickle(LAB / 'cache/m15_level3.pkl'); K = pd.read_pickle(LAB / 'cache/m15_trend.pkl'); LINE = {}
for w, lab in (('all', '2017-20'), ('day', '2011-16')):
    S = prep(w); wks = np.unique(S['多']['wk']); wi = {k: i for i, k in enumerate(wks)}; DL = (-1, -.75, -.5, -.25, 0); su = {k: np.zeros((5, len(wks))) for k in ('1天', '3天')}; ct = np.zeros((5, len(wks)))
    for i, dl in enumerate(DL):
        for sd in ('多', '空'):
            s = S[sd]; T, hi = ev(s, 3, dl); j = [wi[x] for x in s['wk'][T]]; np.add.at(ct[i], j, 1); [np.add.at(su[k][i], j, s['R'][k][T]) for k in su]
    J = rng.integers(0, len(wks), (4000, len(wks)))
    for k in su: m0 = su[k].sum(1) / ct.sum(1); mm = su[k][:, J].sum(2) / ct[:, J].sum(2); d = mm[4] - mm[:4].mean(0); print(f'① {lab} {k}：真線 {m0[4]:+.3f}、往內 4 條假線平均 {m0[:4].mean():+.3f}、差 {m0[4] - m0[:4].mean():+.3f} ADR（95% {np.quantile(d, .025):+.3f}～{np.quantile(d, .975):+.3f}）、真線較高機率 {(d > 0).mean() * 100:.0f}%')
sh = lambda v: v.mean() / v.std() * 246 ** .5; mdd = lambda v: (np.cumprod(1 + v) / np.maximum.accumulate(np.r_[1, np.cumprod(1 + v)])[1:] - 1).min() * 100
print('\n② 名目 0.5 倍、總資金 120（每日比例固定）：放現金｜實際策略｜拿掉平均毛獲利（只剩形狀＋成本）')
for w, lab in (('all', '2017-20'), ('day', '2011-16')):
    for m, nm in ((0, '3天-甲'), (1, '3天-乙')):
        Q, pn, dd, bx = K[w, 3, m]; h = pn.sum(0); yr = len(dd) / 246; cost = (Q.g - Q.r).sum() / yr; gross = Q.g.sum() / len(dd); h0 = h - gross; T = lambda v: (bx + .5 * v) / 1.2; r = Q.r * 100; print(f'  {lab} {nm}：回撤 {mdd(bx / 1.2):.1f}｜{mdd(T(h)):.1f}｜{mdd(T(h0)):.1f}；夏普 {sh(bx):.2f}｜{sh(T(h)):.2f}｜{sh(T(h0)):.2f}；成本 一年 {cost * 50:.1f}%（占主策略）；相關 {np.corrcoef(h, bx)[0, 1]:+.2f}；{len(Q)} 筆合計 {r.sum():+.1f}%、最好 3 筆 {r.nlargest(3).sum():.1f}%、其餘每筆 {(r.sum() - r.nlargest(3).sum()) / (len(r) - 3):+.3f}%')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False, 'font.size': 11.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False, 'axes.edgecolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666', 'text.color': '#191919'}); BL, OR = '#257de0', '#f47230'; fig, ax = plt.subplots(2, 2, figsize=(14, 10.4), dpi=140, facecolor='white'); ax = ax.ravel(); [(a.grid(axis='y', color='#e6e6e6', lw=1), a.set_axisbelow(True), a.axhline(0, color='#666666', lw=1), a.tick_params(length=0)) for a in ax]
def eb(a, x, y, e, c, l, off): a.errorbar(np.asarray(x) + off, y, yerr=e, fmt='o', ms=7, color=c, ecolor=c, elinewidth=1.6, capsize=0, label=l)
import re, subprocess, sys
R = {'all': {'減甲': (.023, .0765, .141, .171), '減乙': (.001, .074, .034, .1605)}, 'day': {'減甲': (.007, .0715, .046, .139), '減乙': (-.034, .078, .082, .135)}}
xs = np.arange(4); a = ax[0]
for w, c, l, o in (('all', BL, '2017～2020', -.09), ('day', OR, '2011～2016', .09)): v = R[w]; eb(a, xs, [v['減甲'][0], v['減甲'][2], v['減乙'][0], v['減乙'][2]], [v['減甲'][1], v['減甲'][3], v['減乙'][1], v['減乙'][3]], c, l, o)
a.set_xticks(xs, ['1 天後\n比同時段', '3 天後\n比同時段', '1 天後\n比同漲幅沒突破', '3 天後\n比同漲幅沒突破']); a.set_title('1. 突破 3 天高低點後，比對照組多走多少', loc='left', weight='bold', fontsize=13); a.legend(frameon=False, loc='upper left')
a = ax[1]
for w, c, l, o in (('all', BL, '2017～2020', -.025), ('day', OR, '2011～2016', .025)): t = F[w][0].iloc[:5]; eb(a, t['平移ADR'], t['三天'], t['三天誤差'], c, l, o)
a.axvspan(-.09, .09, color='#eeeeee', zorder=0); a.set_xticks([-1, -.75, -.5, -.25, 0], ['−1', '−0.75', '−0.5', '−0.25', '真線']); a.set_title('2. 真線 vs 往內平移的假線（3 天後）', loc='left', weight='bold', fontsize=13); a.set_xlabel('線往區間內平移幾倍日振幅', color='#666666')
a = ax[2]
for w, c, l, o in (('all', BL, '2017～2020', -.12), ('day', OR, '2011～2016', .12)): t = F[w][1]; eb(a, range(12), t['一天'], t['一天誤差'], c, l, o)
a.set_xticks(range(12), ['跌破\n低點', *[str(i * 10) for i in range(1, 11)], '突破\n高點']); a.set_title('3. 價格在 3 天區間的位置 → 1 天後漲跌', loc='left', weight='bold', fontsize=13); a.set_xlabel('在 3 天區間的位置（%，越大越靠近高點）', color='#666666')
a = ax[3]
for w, c, l, o in (('all', BL, '2017～2020', -.1), ('day', OR, '2011～2016', .1)): t = F[w][2]; eb(a, range(len(t)), t['三天'], t['三天誤差'], c, l, o)
a.set_xticks(range(len(t)), [f'{x:g}' for x in t['N天']]); a.set_title('4. 換成其他天數（3 天後，比同時段）', loc='left', weight='bold', fontsize=13); a.set_xlabel('突破前幾天的高低點', color='#666666')
[x.set_ylabel('順方向走勢（倍日振幅）' if i != 2 else '漲跌（倍日振幅）', color='#666666') for i, x in enumerate(ax)]; fig.suptitle('3 天高低點沒有穩定的預測力：大多數範圍都跨過 0', x=.02, ha='left', fontsize=17, weight='bold'); fig.text(.02, .932, '點＝平均，直線＝95% 範圍；1 倍日振幅約 1.1%', color='#666666', fontsize=11.5); fig.tight_layout(rect=(0, 0, 1, .925), h_pad=2.5, w_pad=2.5); fig.savefig(LAB / 'cache/level3.png')
