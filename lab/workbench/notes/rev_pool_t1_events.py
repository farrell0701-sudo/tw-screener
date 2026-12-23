# 觀察 O-123（奇數）：在 X1 的營收池裡用 T1 的兩種進場結構（EV1 布林收斂突破、EV2 整理突破 20 日高），有沒有超額？每日事件、同檔 20 個交易日內只取第一次。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'x1_hold_near_high.py'; s_ = f_.read_text(encoding='utf-8'); exec(s_[:s_.index('# --- 一、逐檔')])
EV1, EV2 = (np.asarray(B.F[k], bool) for k in ('EV1', 'EV2')); RKV = np.isfinite(np.asarray(B.get('RKV'), float)); F20 = wb._fwd(20); T0 = rd[st0]; T9 = int(dates.searchsorted(END, 'right')); C_ = d.C
hh = pd.DataFrame(C_).rolling(20, min_periods=15).max().shift(1).to_numpy(); BRK = C_ > hh                      # 一般 20 日收盤新高（對照）
idx = np.searchsorted(np.array(rd), np.arange(T9), 'right') - 1                                        # 每日有效的營收池＝最近一次換股日（含當日）
rows = []
for t in range(T0, T9):
    p = SGo[idx[t]] & V[t] & np.isfinite(F50[t]) & np.isfinite(F20[t]) & np.isfinite(DH[t]); q = el[idx[t]] & ~np.any([SGo[max(idx[t] - z, 0)] for z in range(4)], 0) & V[t] & np.isfinite(F50[t]) & np.isfinite(F20[t]) & np.isfinite(DH[t]); b20, b50 = np.nanmean(F20[t, um[t]]), np.nanmean(F50[t, um[t]])
    nr = DH[t] >= -.05; ne = ~EV1[t] & ~EV2[t]; c = p & nr & ne; c20, c50, nc = (np.nanmean(F20[t, c]) - b20, np.nanmean(F50[t, c]) - b50, c.sum()) if c.sum() >= 3 else (np.nan, np.nan, c.sum())
    for g, m in (('R', p), ('N', q)):
        for j in np.nonzero(m & (EV1[t] | EV2[t] | (BRK[t] if g == 'R' else False)))[0]: rows.append((t, j, dates[t].year, g, EV1[t, j], EV2[t, j], bool(BRK[t, j]), bool(nr[j]), bool(L_[idx[t], j]), bool(RKV[t, j]), F20[t, j] - b20, F50[t, j] - b50, c20, c50, F20[t, j] - COST, F50[t, j] - COST, atr[t, j]))
D = pd.DataFrame(rows, columns=['t', 'j', 'yr', 'g', 'e1', 'e2', 'brk', 'nr', 'held', 't1', 'x20', 'x50', 'c20', 'c50', 'r20', 'r50', 'atr'])
def dd(D, m, cd=20):
    o = np.zeros(len(D), bool); last_ = {}; t_, j_ = D.t.to_numpy(), D.j.to_numpy()
    for k in np.nonzero(np.asarray(m))[0]:
        if t_[k] - last_.get(j_[k], -999) >= cd: o[k] = True; last_[j_[k]] = t_[k]
    return o
def ci(X, v, a, b=None, sub=None):
    x = (X[v] - (X[sub] if sub else 0)).to_numpy(float); g = np.isfinite(x); yy = X.yr.to_numpy() - 2005; f = lambda m: (np.bincount(yy[m & g], x[m & g], 20), np.bincount(yy[m & g], minlength=20)); s, c = f(a); e = s.sum() / c.sum(); z = WT @ s / np.maximum(WT @ c, 1)
    if b is not None: s, c = f(b); e -= s.sum() / c.sum(); z = z - WT @ s / np.maximum(WT @ c, 1)
    return f'{e * 100:+.2f} [{np.percentile(z, 2.5) * 100:+.2f}, {np.percentile(z, 97.5) * 100:+.2f}]'
two = lambda X, v, m, sub: '／'.join(f'{(X[v] - X[sub])[m & k].mean() * 100:+.1f}' for k in ((X.yr <= 2015).to_numpy(), (X.yr > 2015).to_numpy()))
R_, N_ = (D.g == 'R').to_numpy(), (D.g == 'N').to_numpy(); B_ = lambda c: c.to_numpy().astype(bool); e1, e2, br, nr = B_(D.e1), B_(D.e2), B_(D.brk), B_(D.nr)
def ln(nm, m0):
    m = dd(D, m0); x = D[m]; print(f'{nm}：{m.sum()} 筆（每年 {m.sum() / 19.6:.0f}）；20 日 {ci(D, "x20", m)}；50 日 {ci(D, "x50", m)}；比同日營收池貼高未突破者 20 日 {ci(D, "x20", m, sub="c20")}（{two(D, "x20", m, "c20")}）、50 日 {ci(D, "x50", m, sub="c50")}（{two(D, "x50", m, "c50")}）；50 日左尾 {(x.r50 <= -.2).mean():.1%} 右尾 {(x.r50 >= .3).mean():.1%}；20 日中位 {x.r20.median():+.1%}；ATR {x.atr.median():.2%}；貼高 {x.nr.mean():.0%}、已在 X1 名單 {x.held.mean():.0%}'); return m
print('一、營收池內的事件'); a1 = ln('EV1 布林收斂突破', R_ & e1); a2 = ln('EV2 整理突破', R_ & e2); a3 = ln('EV1 或 EV2', R_ & (e1 | e2)); ln('EV1 且 EV2', R_ & e1 & e2); a4 = ln('對照：一般 20 日新高、非 EV1／EV2', R_ & br & ~e1 & ~e2); ln('T1 完整訊號 ∩ 營收池', R_ & B_(D.t1))
print('EV1或EV2 − 一般 20 日新高：20 日', ci(D, 'x20', a3, a4), '50 日', ci(D, 'x50', a3, a4))
print('\n二、只看貼高（≤5%）'); b1 = ln('EV1・貼高', R_ & e1 & nr); b2 = ln('EV2・貼高', R_ & e2 & nr); b4 = ln('一般新高・貼高', R_ & br & ~e1 & ~e2 & nr); ln('EV1／EV2・不貼高', R_ & (e1 | e2) & ~nr); print('貼高內 EV1或EV2 − 一般新高 50 日', ci(D, 'x50', dd(D, R_ & (e1 | e2) & nr), b4))
hl = B_(D.held); print('\n三、X1 還沒買到的（換股日不在名單）vs 已持有'); ln('EV1／EV2・不在 X1 名單', R_ & (e1 | e2) & ~hl); ln('EV1／EV2・貼高、不在 X1 名單', R_ & (e1 | e2) & nr & ~hl); ln('EV1／EV2・已在 X1 名單', R_ & (e1 | e2) & hl)
print('\n四、營收的貢獻：同樣事件、沒有營收訊號的股票'); n3 = dd(D, N_ & (e1 | e2)); n1, n2 = dd(D, N_ & e1), dd(D, N_ & e2)
for nm, a, n in (('EV1', a1, n1), ('EV2', a2, n2), ('EV1 或 EV2', a3, n3)): print(f'{nm}：無營收 {n.sum()} 筆 20 日 {ci(D, "x20", n)} 50 日 {ci(D, "x50", n)}；營收 − 無營收 20 日 {ci(D, "x20", a, n)} 50 日 {ci(D, "x50", a, n)}')
x = D[a3]; print('\n五、扣成本後 T1 式抱 20 日：淨平均', f'{x.r20.mean():+.2%}', '每日', f'{x.r20.mean() / 20 * 1e4:.0f} bp；抱 50 日 {x.r50.mean():+.2%}、每日 {x.r50.mean() / 50 * 1e4:.0f} bp'); xm = [(F20[rd[i], j] - COST, F50[rd[i], j] - COST) for i in range(st0, last + 1) for j in np.nonzero(L_[i] & np.isfinite(F50[rd[i]]))[0]]; xm = np.array(xm); print(f'X1 換股日買：20 日 {np.nanmean(xm[:, 0]):+.2%}（每日 {np.nanmean(xm[:, 0]) / 20 * 1e4:.0f} bp）、50 日 {np.nanmean(xm[:, 1]):+.2%}（{np.nanmean(xm[:, 1]) / 50 * 1e4:.0f} bp）')
