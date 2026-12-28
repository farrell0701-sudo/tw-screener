"""O-203：O-202 主規則拆成多單／空單＋完整單一策略分析與圖（使用者要求；仍只看 2017-05-15～2020-12-31，不改規則、不增變體）
事前預期：空單筆數較少、獲利更集中在 2020-03 與 2018；X1＋SP 大跌週的效果多半來自空單。
每筆淨損益已扣進出成本與換月成本。輸出圖到 argv[1]。"""
import io, contextlib, sys, warnings
warnings.filterwarnings('ignore'); OUT = sys.argv[1]
s_ = open('txf_h60ma.py', encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()): exec(s_.replace('Path(__file__)', "Path('txf_h60ma.py')"))
rr = np.r_[0, c[1:] / c[:-1] - 1]; dl = lambda v: pd.Series(v).groupby(td).sum().reindex(D).fillna(0).to_numpy()
rows = []; pn = {1: np.zeros(len(c)), -1: np.zeros(len(c))}
for a, b, sd, g in T:
    path = sd * (c[a + 1:b + 1] / c[a] - 1); rc = sum(2 * side[t] for t in range(a + 1, b + 1) if isroll[t]); cost = side[a] + side[b] + rc
    pn[sd][a + 1:b + 1] += sd * rr[a + 1:b + 1]; pn[sd][a] -= side[a]; pn[sd][b] -= side[b]
    for t in range(a + 1, b + 1):
        if isroll[t]: pn[sd][t] -= 2 * side[t]
    rows.append(dict(a=a, b=b, sd=sd, net=(g - cost) * 100, hold=b - a, mfe=max(path.max(), 0) * 100, mae=min(path.min(), 0) * 100, bar=int(K.b[a]), d=K.trade_date[a]))
if P[-1] != 0:   # 期末未平倉：損益算進多／空曲線，不列入已完成交易
    sd = int(P[-1]); a = int(np.nonzero(P != sd)[0][-1]); pn[sd][a + 1:] += sd * rr[a + 1:]; pn[sd][a] -= side[a]
    for t in range(a + 1, len(c)):
        if isroll[t]: pn[sd][t] -= 2 * side[t]
    print('期末未平倉', '多' if sd > 0 else '空', K.te[a], f'帳面 {sd * (c[-1] / c[a] - 1) * 100:+.2f}%')
Q = pd.DataFrame(rows); LG, SG_ = dl(pn[1]), dl(pn[-1]); assert np.abs(LG + SG_ - Nn).max() < 1e-9; print('多＋空＝合計：一致')
def ls(v):
    m = k = 0
    for z in v: k = k + 1 if z <= 0 else 0; m = max(m, k)
    return m
def uw(v): e_ = eq(v); pk = np.maximum.accumulate(np.r_[1, e_])[1:]; m = k = 0; return max((lambda s: s)(pd.Series(e_ < pk).groupby((e_ >= pk).cumsum()).sum()))
S = {'合計': (Nn, Q), '只做多': (LG, Q[Q.sd > 0]), '只做空': (SG_, Q[Q.sd < 0])}; tab = {}
for n, (v, q) in S.items():
    r = q.net; tab[n] = {'筆數': len(q), '勝率%': (r > 0).mean() * 100, '賺平均%': r[r > 0].mean(), '賠平均%': r[r <= 0].mean(), '每筆淨%': r.mean(), '獲利因子': r[r > 0].sum() / -r[r <= 0].sum(), '最長連賠': ls(r), '持有中位(根)': q.hold.median(), '年化%': ann(v) * 100, '回撤%': mdd(v) * 100, '夏普': sh(v), 'Calmar': ann(v) / -mdd(v), '最長水下(日)': uw(v), '前半夏普': sh(v[hf]), '後半夏普': sh(v[~hf]), '去20年2-4月夏普': sh(v[~cri]), '扣最好5筆後合計%': r.sum() - r.nlargest(5).sum(), '合計%': r.sum(), '相關X1SP': np.corrcoef(v, B)[0, 1], '最差週平均%': np.expm1(w(v)[worst]).mean() * 100, '在場%': (P == {'只做多': 1, '只做空': -1}.get(n, 9)).mean() * 100 if n != '合計' else (P != 0).mean() * 100}
print(pd.DataFrame(tab).round(2).to_string()); y = np.asarray(D.year); YR = pd.DataFrame({n: {int(a): (np.prod(1 + v[y == a]) - 1) * 100 for a in np.unique(y)} for n, (v, _) in S.items()}); YR['一直做多'] = {int(a): (np.prod(1 + al[y == a]) - 1) * 100 for a in np.unique(y)}; print('\n分年%\n', YR.round(1).to_string())
rng = np.random.default_rng(203); k0 = int(np.argmax(td >= np.datetime64(start)))
for n, sd in (('多', 1), ('空', -1)): p_ = np.where(P[k0:] == sd, sd, 0.); r_ = rr[k0:]; z = lambda q: q.mean() / q.std(); z0 = z(p_ * r_); print(n, '單 勝過隨機平移', f'{np.mean([z(np.roll(p_, int(j)) * r_) < z0 for j in rng.integers(200, len(p_) - 200, 2000)]):.0%}')
Q['持有'] = pd.cut(Q.hold, [0, 3, 19, 60, 9999], labels=['1～3根', '4～19根', '20～60根', '60根以上']); HB = Q.groupby(['持有', 'sd'], observed=False).net.agg(['size', 'sum', 'mean']).round(2); print(HB.to_string()); Q['時段'] = np.where(Q.bar < 7, '夜盤前半', np.where(Q.bar < 14, '夜盤後半', '日盤')); print(Q.groupby(['時段', 'sd']).net.agg(['size', 'sum', 'mean']).round(3).to_string())
wi = Q[Q.net > 0]; print('賺錢單 最高浮盈平均', round(wi.mfe.mean(), 2), '實得', round(wi.net.mean(), 2), '｜曾浮盈≥0.5% 最後賠錢的比例', f'{(Q[Q.mfe >= .5].net <= 0).mean():.0%}', '（', int((Q.mfe >= .5).sum()), '筆）')
WK = pd.DataFrame({'X1＋SP': np.expm1(bw) * 100, '多': np.expm1(w(LG)) * 100, '空': np.expm1(w(SG_)) * 100})[worst.to_numpy()].sort_values('X1＋SP'); print(WK.round(2).to_string())
for n, v in (('只有X1＋SP', 0 * Nn), ('＋0.5合計', Nn), ('＋0.5只做空', SG_), ('＋0.5只做多', LG)):
    q = B + .5 * v; print(n, f'年化 {ann(q):.1%} 回撤 {mdd(q):.1%} 夏普 {sh(q):.2f}｜去危機 回撤 {mdd(q[~cri]):.1%} 夏普 {sh(q[~cri]):.2f}')
TB = Q.nlargest(8, 'net'); print('最賺 8 筆'); [print(' ', '多' if z.sd > 0 else '空', str(K.te[z.a])[:16], '→', str(K.te[z.b])[:16], f'{z.net:+.1f}%') for z in TB.itertuples()]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False, 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666', 'text.color': '#191919', 'figure.facecolor': '#ffffff', 'axes.facecolor': '#ffffff', 'axes.titlelocation': 'left', 'axes.titlesize': 13, 'axes.titleweight': 'bold'})
CL, CS, CT, CG = '#257de0', '#f47230', '#191919', '#a3a29a'; pc = lambda v: (eq(v) - 1) * 100
fig, ax = plt.subplots(4, 2, figsize=(15, 20)); ax = ax.ravel(); [a.grid(axis='y', color='#e7e7e7', lw=.8) or a.set_axisbelow(True) for a in ax]
a = ax[0]
for v, k, l in ((Nn, CT, '合計'), (LG, CL, '只做多'), (SG_, CS, '只做空')): a.plot(D, pc(v), color=k, lw=2, label=l)
a.set_title('1. 累積淨報酬（%）'); a.legend(frameon=False, loc='upper left'); a.axhline(0, color='#c2c2c2', lw=1)
a = ax[1]
for v, k, l in ((Nn, CT, '合計'), (LG, CL, '只做多'), (SG_, CS, '只做空')): e_ = eq(v); a.plot(D, (e_ / np.maximum.accumulate(np.r_[1, e_])[1:] - 1) * 100, color=k, lw=1.6, label=l)
a.set_title('2. 從高點回落（%）'); a.legend(frameon=False, loc='lower left')
def bars(a, X, L_, S__, f='{:+.1f}'):
    i = np.arange(len(X))
    for o, v, k, l in ((-.2, L_, CL, '多單'), (.2, S__, CS, '空單')):
        a.bar(i + o, v, .37, color=k, label=l)
        for j, z in enumerate(v): a.annotate(f.format(z), (j + o, z), xytext=(0, 3 if z >= 0 else -3), textcoords='offset points', ha='center', va='bottom' if z >= 0 else 'top', fontsize=9.5, color='#666666')
    a.set_xticks(i, X); a.axhline(0, color='#8a8982', lw=1); a.margins(y=.14); a.legend(frameon=False)
bars(ax[2], [f'{k}' + ('（5月起）' if k == 2017 else '') for k in YR.index], YR['只做多'], YR['只做空']); ax[2].set_title('3. 每年淨報酬（%）'); ax[2].legend(frameon=False, loc='upper left')
a = ax[3]; bn = np.arange(-2, 10.5, .5); cl_ = Q.net.clip(-2, 9.9); a.hist([cl_[Q.sd > 0], cl_[Q.sd < 0]], bins=bn, stacked=True, color=[CL, CS], label=['多單', '空單'], edgecolor='#ffffff', lw=1.2); a.set_title('4. 每筆淨損益分布（筆數）'); a.set_xlabel('每筆淨損益（%）；最右一格含 10% 以上'); a.legend(frameon=False); n10 = int((Q.net >= 9.5).sum()); a.annotate(f'9.5% 以上只有 {n10} 筆\n最大 {Q.net.max():+.1f}%', (9.75, n10), xytext=(0, 45), textcoords='offset points', ha='right', color='#666666', arrowprops=dict(arrowstyle='-', color='#a3a29a')); a.axvline(0, color='#8a8982', lw=1)
hs = HB['sum'].unstack(); bars(ax[4], [f'{k}\n{int(HB["size"].unstack().loc[k].sum())} 筆' for k in hs.index], hs[1], hs[-1]); ax[4].set_title('5. 依持有時間：合計淨損益（%）')
o = np.sort(Q.net)[::-1]; a = ax[5]; a.plot(np.arange(1, len(o) + 1), np.cumsum(o), color=CT, lw=2); a.set_title('6. 由最賺排到最賠，累加淨損益（%）'); a.set_xlabel('筆數'); a.axhline(o.sum(), color=CG, lw=1.2, ls='--'); a.annotate(f'最後合計 {o.sum():+.1f}%', (len(o), o.sum()), xytext=(-4, 6), textcoords='offset points', ha='right', color='#666666'); a.set_ylim(0)
W8 = WK.head(8); bars(ax[6], [f'{k[2:7]}\n組合 {v:.1f}' for k, v in zip(W8.index, W8['X1＋SP'])], W8['多'], W8['空']); ax[6].set_title('7. X1＋SP 最慘的 8 週，這個策略賺多少（%）'); ax[6].tick_params(axis='x', labelsize=9)
a = ax[7]
for v, k, l in ((B, CG, '只有 X1＋SP'), (B + .5 * Nn, CT, '＋0.5 倍（多空都做）'), (B + .5 * SG_, CS, '＋0.5 倍（只做空）')): e_ = eq(v); a.plot(D, (e_ / np.maximum.accumulate(np.r_[1, e_])[1:] - 1) * 100, color=k, lw=1.6, label=l)
a.set_title('8. 加到 X1＋SP 上，從高點回落（%）'); a.legend(frameon=False, loc='lower left')
fig.suptitle('台指期 小時K × 60MA 順勢策略｜2017-05～2020-12｜全日盤、已扣成本、1 倍', x=.02, ha='left', fontsize=17, fontweight='bold'); fig.tight_layout(rect=(0, 0, 1, .975), h_pad=2.5, w_pad=2.5); fig.savefig(OUT, dpi=110)
