# 觀察 O-135（奇數）：貼高條件用哪一天的收盤看（上月中～當月 11 日），對 X1 與各股池的影響（使用者提出：取 1～11 號）。買進日固定為現行（10 日後第 1 個交易日的隔日開盤），營收固定用換股日已知的那份 → 無前視。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'x1_timing_sensitivity.py'; s0_ = f_.read_text(encoding='utf-8'); exec(s0_[:s0_.index("R0, rec0 = run(")].replace('__file__', repr(str(f_))))
DHa, WR = np.asarray(B.get('DHC250'), float), np.asarray(B.get('WR50'), float); bs = [t for t in bd if t >= S0]; VV = np.asarray(X.V); PO = np.asarray(B.get('pool'), bool)
with contextlib.redirect_stdout(io.StringIO()): um = wb._mask(wb.universe(min_amt_q=0.2, parity='all')); sp = lambda a: pd.DataFrame(d.C).ewm(span=a, adjust=False).mean().to_numpy(); pd_ = np.where(np.isfinite(d.C).cumsum(0) >= 200, sp(12) / sp(200) - 1, np.nan)
QT = ((pd_ >= .10) & (atr < .025)) | ((pd_ >= .30) & (pd_ < .50) & (atr >= .025) & (atr < .0426))
def day(t, D):                                                        # D＝(月差, 日)：該日或之前最近一個交易日
    y, m = dt[t].year, dt[t].month; m += D[0]; y, m = (y - 1, m + 12) if m < 1 else (y, m); return int(dt.searchsorted(pd.Timestamp(y, m, D[1]), side='right')) - 1
DS = [(-1, 15), (-1, 20), (-1, 25)] + [(0, k) for k in range(1, 12)]; lab = lambda D: ('上月 ' if D[0] else '') + f'{D[1]} 日'
nh = lambda q, j: (DHa[q, j] >= -.05) & (WR[q, j] < 20) & VV[q, j]; revp = {t: (lambda c: c[par[c]])(X.pool(t)) for t in bd}
def rv(fn): 
    global lst
    old = lst; ex = shift(1); m = {t: fn(t) for t in bd}; lst = lambda t: m[t]; r, rec = run(ex); lst = old; return r, rec
al = np.ones(A1 - A0, bool); R0, rec0 = run(shift(1)); print('現行（換股日收盤看貼高）', fm(met(R0, E_)), '｜', fm(met(R0, ~E_)), '全期', fm(met(R0, al)))
print('\n一、X1：貼高與 W%R 都用 D 日收盤；營收、買賣日不變（年化／回撤／Calmar 2005–15｜2016–24；全期）'); OUT = []
for D in DS:
    r, rec = rv(lambda t: (lambda j: j[nh(day(t, D), j)])(revp[t])); ov = np.mean([len(np.intersect1d(revp[t][nh(day(t, D), revp[t])], lst(t))) / max(len(lst(t)), 1) for t in bs if len(lst(t))]); r2, _ = rv(lambda t: (lambda j: j[(DHa[day(t, D), j] >= -.05) & (WR[t, j] < 20) & VV[t, j]])(revp[t])); a, b, c = met(r, E_), met(r, ~E_), met(r, al); OUT.append([D, a, b, c, ov]); print(f'{lab(D)}：{fm(a)}｜{fm(b)}；全期 {fm(c)}；{np.mean([x[1] for x in rec]):.1f} 檔、和現行名單相同 {ov:.0%}；每年−現行 {yd(r, R0)}　｜只有離高用 D 日、W%R 用換股日：{met(r2, al)[0]:+.1%}／{met(r2, al)[2]:.2f}（{yd(r2, R0)}）')
# 二、每檔報酬 by 股池：A 兩天都貼高、B 只有 D 日、C 只有換股日
W = np.array([np.bincount(np.random.default_rng(i).integers(0, 20, 20), minlength=20) for i in range(3000)])
def est(d_, c, a, b=None):
    y = d_.y.to_numpy() - 2005; v = d_[c].to_numpy(float); f = lambda m: (np.bincount(y[m & np.isfinite(v)], v[m & np.isfinite(v)], 20), np.bincount(y[m & np.isfinite(v)], minlength=20)); p, q = f(a); z = W @ p / np.maximum(W @ q, 1); e = p.sum() / max(q.sum(), 1); h = [p[:11].sum() / max(q[:11].sum(), 1), p[11:].sum() / max(q[11:].sum(), 1)]
    if b is not None: p, q = f(b); z = z - W @ p / np.maximum(W @ q, 1); e -= p.sum() / q.sum(); h = [h[0] - p[:11].sum() / q[:11].sum(), h[1] - p[11:].sum() / q[11:].sum()]
    return f'{e * 100:+.2f} [{np.percentile(z, 2.5) * 100:+.2f}, {np.percentile(z, 97.5) * 100:+.2f}]（{h[0] * 100:+.2f}／{h[1] * 100:+.2f}）'
rows = []; px = lambda t, j: np.where(X.OA[t, j] > 0, X.OA[t, j], X.Cf[t, j])
for i, t in enumerate(bs[:-1]):
    e, n_ = t + 1, bs[i + 1] + 1; u = np.nonzero(X.U[t] & par & VV[e] & (X.OA[e] > 0) & ~X.LU[e])[0]; r = px(n_, u) / X.OA[e, u] - 1; x = r - np.nanmean(r); inr = np.isin(u, revp[t]); D1 = day(t, (0, 1)); o = dict(y=dt[e].year, i=i, j=u, r=r, x=x, rev=inr, tld=PO[t, u], qt=QT[t, u] & um[t, u], b=nh(t, u), wr1=X.Cf[t, u] / X.Cf[D1, u] - 1, up=X.Cf[D1, u] / X.Cf[D1 - 21, u] - 1)
    for D in DS: o[lab(D)] = nh(day(t, D), u)
    rows.append(pd.DataFrame(o))
Q = pd.concat(rows, ignore_index=True); GP = {'營收池': Q.rev, 'T_ld 池（非營收）': Q.tld & ~Q.rev, '階梯池（非營收）': Q.qt & ~Q.rev, '其他一般股票': ~Q.rev & ~Q.tld & ~Q.qt}; GP = {k: v.to_numpy(bool) for k, v in GP.items()}; bb = Q.b.to_numpy(bool)
print('\n二、各股池：用 D 日看貼高，換股日買、抱到下次換股，比同日全股池多幾點（每檔平均、未扣成本）')
for k, g in GP.items():
    print(f'{k}（每期 {g.sum() / Q.i.nunique():.0f} 檔，全池 {est(Q, "x", g)}）'); print('   ', '  '.join(f'{lab(D)} {Q.x[g & Q[lab(D)].to_numpy(bool)].mean() * 100:+.2f}' for D in DS), f'  換股日 {Q.x[g & bb].mean() * 100:+.2f}')
print('\n三、1 日 vs 換股日：三群'); a1 = Q['1 日'].to_numpy(bool)
for k, g in GP.items():
    A, B1, C = g & a1 & bb, g & a1 & ~bb, g & ~a1 & bb; print(k)
    for nm, m in (('兩天都貼高', A), ('只有 1 日（公布期掉下來）', B1), ('只有換股日（公布期才漲上來）', C), ('兩天都沒有', g & ~a1 & ~bb)): q = Q[m]; print(f'   {nm}：每期 {m.sum() / Q.i.nunique():.1f} 檔 {est(Q, "x", m)}；≤−15% {(q.r <= -.15).mean():.1%} ≥+30% {(q.r >= .3).mean():.1%}；公布期漲幅 {q.wr1.mean() * 100:+.1f}%')
    print('   只有換股日 − 兩天都貼高', est(Q, 'x', C, A), '；只有換股日 − 只有 1 日', est(Q, 'x', C, B1))
print('\n四、「市場認同」直接量：貼高股依公布期漲幅（1 日收盤→換股日收盤，減全股池）分 3 組'); Q['ann'] = Q.wr1 - Q.groupby('i').wr1.transform('mean')
for k, g in GP.items():
    m = g & bb; s = Q[m]; c3 = np.ceil(s.groupby('i').ann.rank(pct=True, method='first') * 3).clip(1, 3); lo, mi, hi = (np.zeros(len(Q), bool) for _ in range(3)); lo[s.index[c3 == 1]] = True; mi[s.index[c3 == 2]] = True; hi[s.index[c3 == 3]] = True; print(f'{k}：低 {est(Q, "x", lo)}（公布期 {Q.wr1[lo].mean() * 100:+.1f}%）｜中 {est(Q, "x", mi)}｜高 {est(Q, "x", hi)}（{Q.wr1[hi].mean() * 100:+.1f}%）｜高−低 {est(Q, "x", hi, lo)}；≤−15% {(Q.r[lo] <= -.15).mean():.1%}→{(Q.r[hi] <= -.15).mean():.1%}、≥+30% {(Q.r[lo] >= .3).mean():.1%}→{(Q.r[hi] >= .3).mean():.1%}')
Q['pre'] = Q.up - Q.groupby('i').up.transform('mean'); g = GP['營收池'] & bb; s = Q[g]; c3 = np.ceil(s.groupby('i').pre.rank(pct=True, method='first') * 3).clip(1, 3); lo, hi = np.zeros(len(Q), bool), np.zeros(len(Q), bool); lo[s.index[c3 == 1]] = True; hi[s.index[c3 == 3]] = True; print('對照：X1 名單依「公布前一個月漲幅」分組 低', est(Q, 'x', lo), '高', est(Q, 'x', hi), '高−低', est(Q, 'x', hi, lo))
