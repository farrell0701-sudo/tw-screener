# 觀察 O-177（奇數）：SP 近高（離 250 日高 ≤5%）的三種來路比較（使用者想法）：①短期轉強攻上來 ②長期平穩、一直在高點附近 ③近期持續創新高（使用者認為 SP 較少）
# 事前寫定（切點只看過檔數分布，沒看報酬）：
#   持續創高＝近 20 日有 ≥4 天收盤創 250 日新高（同 O-115）；其餘依近 60 日最深離高：<−10% ＝短期轉強、≥−10% ＝長期平穩。三型互斥、合計 100%；持續創高另拆「從遠處來／一直在附近」
#   名單＝L-311 規則、奇數；對照＝X1 主候選、股池近高（全部股票）；50 日＝隔日開盤進、50 日後開盤出，減同日股池平均；另報到下次換股、250 日；左尾＝扣 0.77% 後 ≤−20%（250 日 ≤−30%）
#   「某型真的不同」＝該型 − 其他兩型（同日配對）50 日 |差| ≥1.5 點、90%（年區塊）不含 0、兩期同號；敏感度 8 種切點（60／120 日 × −10／−15% × ≥3／≥5 天）至少 6 種同號
#   「使用者猜 SP 較少持續創高」＝占比低於 X1 且兩期皆是（另和股池近高比）
#   資料：奇數、2007-01～2024-09 訊號、排除 2013～2014；保留集未看
from pathlib import Path
src = (Path(__file__).resolve().parent / 'sp_coords.py').read_text(encoding='utf-8'); exec(src[:src.index("Q = pd.concat(o, ignore_index=True)")].replace("def pl(a):", "PL = {}\ndef pl(a):"))
for i in allm:
    a = A2[i]
    if dt[a].year < 2007 or dt[a].year in (2013, 2014) or a + 51 >= LAST: continue
    u, p = pl(a); add('股池近高', a, u[DH[a, u] >= -.05], p)
Cc = C.copy(); HH = Cc.rolling(250, min_periods=200).max(); DD_ = (Cc / HH - 1); NH = ((Cc >= HH * .99999) & Cc.notna()).rolling(20).sum().to_numpy(); MN = {L: DD_.rolling(L, min_periods=int(L * .8)).min().to_numpy() for L in (60, 120)}; DDn = DD_.to_numpy(); Cn = Cc.ffill().to_numpy()
Q = pd.concat(o, ignore_index=True); Q = Q[Q.g.isin(['SP 近高（L-311）', 'X1 主候選', '股池近高'])].reset_index(drop=True); t_, j_ = Q.t.to_numpy(), Q.j.to_numpy(); Q['nh'] = NH[t_, j_]; Q['m60'] = MN[60][t_, j_]; Q['m120'] = MN[120][t_, j_]; Q['late'] = Q.y >= 2016; Q['si'], Q['ai'] = np.digitize(Q.sp, SBd), np.digitize(Q['at'], ABd)
nm = ['短期轉強', '長期平穩', '持續創高']; ty = lambda q, L=60, k=-.10, h=4: np.where(q.nh >= h, nm[2], np.where(q[f'm{L}'] < k, nm[0], nm[1])); Q['ty'] = ty(Q); Q['far'] = Q.m60 < -.10
days_ = sorted(set(t_)); nxt = {}; rd_ = {'SP': sorted({a for g, a in zip(Q.g, Q.t) if g != 'X1 主候選'}), 'X1': sorted(set(Q.t[Q.g == 'X1 主候選']))}
allA = {'SP': [A2[i] for i in allm], 'X1': list(xd.rd)}; H1, EX, E2 = 61, np.full((len(Q), 61), np.nan), np.full((len(Q), 2), np.nan); P50 = np.full(len(Q), np.nan)
for t, ix in Q.groupby('t').groups.items():
    ix = np.asarray(ix); u, _ = pl(t); b = X.V[t + 1, u] & (X.OA[t + 1, u] > 0) & ~X.LU[t + 1, u] & ~X.OS[t + 1, u]; u = u[b]; j = Q.j.to_numpy()[ix]
    for h in range(1, H1):
        if t + 1 + h < LAST: EX[ix, h] = op(t + 1 + h, j) / op(t + 1, j) - np.nanmean(op(t + 1 + h, u) / op(t + 1, u))
    EX[ix, 0] = 0; k = 'X1' if Q.g[ix[0]] == 'X1 主候選' else 'SP'
    for m_, kk in ((Q.g.to_numpy()[ix] == 'X1 主候選', 'X1'), (Q.g.to_numpy()[ix] != 'X1 主候選', 'SP')):
        n_ = next((v for v in allA[kk] if v > t), None)
        if m_.any() and n_ and n_ + 1 < LAST: E2[ix[m_], 0] = op(n_ + 1, j[m_]) / op(t + 1, j[m_]) - np.nanmean(op(n_ + 1, u) / op(t + 1, u))
    if t + 251 < LAST: E2[ix, 1] = op(t + 251, j) / op(t + 1, j) - np.nanmean(op(t + 251, u) / op(t + 1, u)); P50[ix] = op(t + 251, j) / op(t + 1, j) - 1
Q['m1'], Q['e250'], Q['r250'] = E2[:, 0], E2[:, 1], P50; P = lambda v, k=1: f'{v * 100:+.{k}f}'
def bs(v, y): z = pd.DataFrame(dict(v=np.asarray(v, float), y=np.asarray(y))).dropna(); M = z.groupby('y').v.agg(['sum', 'size']).to_numpy(); w = np.array([M[ix].sum(0) for ix in rg.integers(0, len(M), (4000, len(M)))]); w = w[:, 0] / w[:, 1]; return z.v.mean(), *np.percentile(w, [5, 95]), z.v[z.y <= 2015].mean(), z.v[z.y > 2015].mean(), len(z)
fm = lambda b: f'{P(b[0])}（{P(b[1])}～{P(b[2])}；{P(b[3])}／{P(b[4])}）'; G = ['SP 近高（L-311）', 'X1 主候選', '股池近高']; dY = lambda v: dt[v.index].year
def pair(q, m, c='e'): v = (q[m].groupby('t')[c].mean() - q[~m].groupby('t')[c].mean()).dropna(); return bs(v, dY(v))
print('一、占比（2007–15／2016–24）'); [print(f'  {g}：' + '、'.join(f'{n} {(q.ty == n).mean():.0%}（{(q.ty[~q.late] == n).mean():.0%}／{(q.ty[q.late] == n).mean():.0%}）' for n in nm) + f'；持續創高中從遠處來 {q.far[q.ty == nm[2]].mean():.0%}') for g in G for q in [Q[Q.g == g]]]
for g in G:
    q = Q[Q.g == g]; print(f'\n═══ {g}（{len(q)} 筆）')
    for n in nm + ['└ 持續創高・從遠處來', '└ 持續創高・一直在附近']:
        m = (q.ty == n) if n in nm else (q.ty == nm[2]) & (q.far if '遠' in n else ~q.far); w = q[m]; print(f'  {n}（{len(w)} 筆、每月 {len(w) / q.t.nunique():.1f}）：到下次換股 {fm(bs(w.m1, w.y))}｜50 日 {fm(bs(w.e, w.y))}｜250 日 {fm(bs(w.e250, w.y))}｜左尾 50 日 {(w.r <= -.2).mean():.1%}、250 日 {(w.r250 <= -.3).sum() / w.r250.notna().sum():.1%}、右尾 {(w.r >= .3).mean():.1%}、勝率 {(w.r > 0).mean():.0%}、平均÷標準差 {w.e.mean() / w.e.std():.2f}｜價差 {w.sp.median():+.0f}%、ATR {w["at"].median():.1f}%、離高 {w.dh.median():.1%}、前 60 日 {P(np.nanmedian(Cn[w.t, w.j] / Cn[w.t - 60, w.j] - 1), 0)}%')
    print('  同日差（該型 − 其他兩型）：')
    for n in nm:
        m = q.ty == n; b = {c: pair(q, m, c) for c in ('m1', 'e', 'e250')}; sg = [pair(q, pd.Series(ty(q, L, k, h), q.index) == n)[0] for L in (60, 120) for k in (-.10, -.15) for h in (3, 5)]; ok = abs(b['e'][0]) >= .015 and b['e'][1] * b['e'][2] > 0 and b['e'][3] * b['e'][4] > 0 and sum(np.sign(sg) == np.sign(b['e'][0])) >= 6; print(f'    {n}：到下次換股 {fm(b["m1"])}、50 日 {fm(b["e"])}、250 日 {fm(b["e250"])}［{b["e"][5]} 月］；敏感度同號 {int(sum(np.sign(sg) == np.sign(b["e"][0])))}／8（{P(min(sg))}～{P(max(sg))}）{"  ★" if ok else ""}')
print('\n二、同型比（SP 近高 − 股池近高同型，同日）；SP 近高 − X1 同型'); S, N_, X_ = (Q[Q.g == g] for g in ('SP 近高（L-311）', '股池近高', 'X1 主候選'))
for n in nm: v = (S[S.ty == n].groupby('t').e.mean() - N_[N_.ty == n].groupby('t').e.mean()).dropna(); a, b = S[S.ty == n], X_[X_.ty == n]; print(f'  {n}：− 股池 {fm(bs(v, dY(v)))}；SP {P(a.e.mean())} vs X1 {P(b.e.mean())}、左尾 {(a.r <= -.2).mean():.1%} vs {(b.r <= -.2).mean():.1%}')
print('\n三、控制波動（同日，名單內 ln ATR 回歸殘差）後的同日差 50 日')
for g in G[:2]:
    q = Q[Q.g == g].copy(); q = q[q.groupby('t').j.transform('size') >= 6]; la = np.log(q['at']); x_ = la - la.groupby(q.t).transform('mean'); y_ = q.e - q.e.groupby(q.t).transform('mean'); q['res'] = q.e - x_ * ((x_ * y_).sum() / (x_ ** 2).sum()); print(f'  {g}：' + '、'.join(f'{n} {fm(pair(q, q.ty == n, "res"))}' for n in nm))
print('\n四、座標（SP 近高）'); [print(f'  {n}：左下（V1～V2、價差 0～20%） {((w.ai <= 1) & w.si.between(2, 4)).mean():.0%}、階梯 {np.mean([(a, b) in STAIR for a, b in zip(w.si, w.ai)]):.0%}、右上（V4～V5、價差 ≥20%） {((w.ai >= 3) & (w.si >= 5)).mean():.0%}、價差 <5% {(w.sp < 5).mean():.0%}') for n in nm for w in [S[S.ty == n]]]
q = S; lo = q.sp < 5; print('  價差 <5% 的組成：' + '、'.join(f'{n} {(q.ty[lo] == n).mean():.0%}' for n in nm) + '；各型內 價差 <5% vs ≥5% 50 日 ' + '、'.join(f'{n} {P(q.e[lo & (q.ty == n)].mean())}（{(lo & (q.ty == n)).sum()}）/{P(q.e[~lo & (q.ty == n)].mean())}' for n in nm))
Q.to_pickle('/tmp/o177.pkl')
import matplotlib.ticker as mt
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 12}); INK, INK2 = '#222222', '#666666'; COL = dict(zip(nm, ['#2a78d6', '#1baf7a', '#eb6834']))
fig, ax = plt.subplots(1, 3, figsize=(20, 7.6), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15])); a = ax[0]
for y_, g in enumerate(G[::-1]):
    l = 0; q = Q[Q.g == g]
    for n in nm: v = (q.ty == n).mean() * 100; a.barh(y_, v, left=l, height=.55, color=COL[n], ec='white', lw=2, label=n if y_ == 0 else None); a.text(l + v / 2, y_, f'{v:.0f}%', ha='center', va='center', color='white', fontsize=14, fontweight='bold'); l += v
a.set_yticks(range(3), ['股池近高\n（全部股票）', 'X1 主候選', 'SP 近高']); a.set_xlim(0, 100); a.set_xticks([]); a.set_title('三種來路各占多少', loc='left', fontsize=14); a.legend(loc='upper center', bbox_to_anchor=(.45, -.02), ncol=3, frameon=False, fontsize=12)
a = ax[1]; k = np.arange(-120, 1)
for n in nm: w = S[(S.ty == n) & (S.t > 400)]; v = np.nanmedian(np.stack([DDn[w.t.to_numpy() + h, w.j.to_numpy()] for h in k]), 1) * 100; a.plot(k, v, color=COL[n], lw=2.4, label=n); print(f'  路徑 {n}：訊號前 120／60／20 日 離高中位 {v[0]:.1f}／{v[60]:.1f}／{v[100]:.1f}、當日 {v[-1]:.1f}')
a.axhline(0, color=INK2, lw=.8); a.set_title('SP 近高：訊號前 120 日離高點多遠（中位數）', loc='left', fontsize=14); a.set_xlabel('離訊號日的交易日數'); a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f'{v:.0f}%')); a.legend(frameon=False, loc='lower right')
a = ax[2]; m = (Q.g == G[0]).to_numpy(); en = []
for n in nm: v = np.nanmean(EX[m & (Q.ty == n).to_numpy()], 0) * 100; a.plot(range(H1), v, color=COL[n], lw=2.4, label=n); en.append((v[-1], n)); print(f'  之後 {n}：10／20／40／60 日 ' + '／'.join(f'{v[h]:+.1f}' for h in (10, 20, 40, 60)))
a.axhline(0, color=INK2, lw=.8); a.set_title('SP 近高：訊號後累計贏股池（平均）', loc='left', fontsize=14); a.set_xlabel('買進後的交易日數'); a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f'{v:+.0f}%')); a.legend(frameon=False, loc='upper left')
for a in ax: [a.spines[s_].set_visible(False) for s_ in ('top', 'right')]
ax[0].spines['left'].set_visible(False); ax[0].spines['bottom'].set_visible(False); ax[0].tick_params(length=0); [a.grid(axis='y', color='#e6e6e6', lw=.8) for a in ax[1:]]; [a.set_axisbelow(True) for a in ax]
fig.suptitle('SP 近高的三種來路｜奇數代碼、2007-01～2024-09（不含 2013～2014）', fontsize=16, x=.01, ha='left', color=INK)
fig.text(.01, .01, '持續創高＝近 20 日有 4 天以上創 250 日新高；其餘依近 60 日最深離高：超過 10% 為短期轉強，10% 以內為長期平穩。贏股池＝減同日股池平均，未扣成本。', fontsize=11, color=INK2); fig.tight_layout(rect=(0, .04, 1, .95)); fig.savefig(Path(__file__).parent / 'out_send' / 'fig_SP近高三種來路.png', dpi=110)
