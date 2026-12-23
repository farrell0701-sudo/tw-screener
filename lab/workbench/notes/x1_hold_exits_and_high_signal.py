# 觀察 O-121（奇數）：①續抱股（仍貼高）加較嚴的停利停損；②X1 判定貼高時引用的 52 週高點，創高那天有沒有營收訊號。沿用 x1_hold_near_high.py 的資料。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'x1_hold_near_high.py'; s_ = f_.read_text(encoding='utf-8'); exec(s_[:s_.index('# --- 一、逐檔')])
C_ = d.C; O_ = d.Ofill; COSTX = .0107
def seg(i, j, kind, x):
    """續抱段：rd[i] 隔日開盤起，到下次換股隔日開盤；收盤觸發、隔日開盤賣。回傳（報酬, 持有日數, 是否觸發）"""
    a, b = rd[i] + 1, rd[i + 1] + 1; p0 = O_[a, j]; c = C_[a:b, j]; at = atr[rd[i], j]
    if kind == 'none': return O_[b, j] / p0 - 1, b - a, False
    cc = pd.Series(c).ffill().to_numpy()
    if kind == 'stop': h = cc <= p0 * (1 - x)
    elif kind == 'take': h = cc >= p0 * (1 + x)
    elif kind == 'both': h = (cc <= p0 * (1 - x[0])) | (cc >= p0 * (1 + x[1]))
    elif kind == 'trail': h = cc < np.maximum.accumulate(np.r_[p0, cc])[1:] * (1 - x)
    elif kind == 'atr': h = cc < np.maximum.accumulate(np.r_[p0, cc])[1:] * (1 - x * at)
    elif kind == 'dh': h = np.nan_to_num(DH[a:b, j], nan=0) < -x
    k = np.nonzero(h[:-1])[0]
    return (O_[a + k[0] + 1, j] / p0 - 1, k[0] + 1, True) if len(k) else (O_[b, j] / p0 - 1, b - a, False)
EX = [('抱到換股（對照）', 'none', 0), ('停損 5%', 'stop', .05), ('停損 8%', 'stop', .08), ('停損 12%', 'stop', .12), ('停利 10%', 'take', .10), ('停利 20%', 'take', .20), ('停損 5%＋停利 10%', 'both', (.05, .10)), ('停損 8%＋停利 20%', 'both', (.08, .20)), ('移動停損 5%', 'trail', .05), ('移動停損 8%', 'trail', .08), ('移動停損 2×ATR', 'atr', 2), ('移動停損 3×ATR', 'atr', 3), ('每日離高 >5% 就賣', 'dh', .05), ('每日離高 >10% 就賣', 'dh', .10)]
F1_ = lambda i, j, g: near[i, j]; F2_ = lambda i, j, g: near[i, j] and g >= 1.2
def exts(rule):
    o, pos = [], {}
    for i in range(st0, last + 1):
        for j in list(pos):
            if L_[i, j]: continue
            if rule(i, j, pos[j]) and np.isfinite(RT[i, j]): o.append((i, j, yr[i]))
            else: del pos[j]
        for j in np.nonzero(L_[i] & ~LUn[i] & np.isfinite(RT[i]))[0]: pos.setdefault(j, 1.0)
        for j in list(pos): pos[j] *= 1 + np.nan_to_num(RT[i, j])
    return o
def bs(v, y): a, c = np.bincount(y - 2005, v, 20), np.bincount(y - 2005, minlength=20); z = WT @ a / np.maximum(WT @ c, 1); return f'{a.sum() / c.sum() * 100:+.2f} [{np.percentile(z, 2.5) * 100:+.2f}, {np.percentile(z, 97.5) * 100:+.2f}]'
print('一、續抱那個月，不同出場（原始報酬、未扣成本；差＝相對抱到換股）')
for nm, rule in (('貼高全部續抱', F1_), ('已賺 ≥20% 且貼高', F2_)):
    E = exts(rule); y = np.array([e[2] for e in E]); print(f'\n{nm}：{len(E)} 個月次'); b = None
    for en, k, x in EX:
        r = np.array([seg(i, j, k, x) for i, j, _ in E], float); v = r[:, 0]; b = v if b is None else b; print(f'  {en}：平均 {v.mean():+.2%} 中位 {np.median(v):+.1%}；差 {bs(v - b, y)}（{(v - b)[y <= 2015].mean() * 100:+.2f}／{(v - b)[y > 2015].mean() * 100:+.2f}）；≤−10% {(v <= -.1).mean():.0%} ≥+20% {(v >= .2).mean():.0%}；觸發 {r[:, 2].mean():.0%}、抱 {r[:, 1].mean():.0f} 日、每日 {v.sum() / r[:, 1].sum() * 1e4:.0f} bp')
def port2(rule, kind='none', x=0, allx=False, cs=COSTX):
    cash, pos, cost, stop, V_, ex = 1.0, {}, {}, set(), [], []
    for i in range(st0, last + 1):
        tot = cash + sum(pos.values()); keep = [j for j in pos if j not in stop and (L_[i, j] or rule(i, j, pos[j] / cost[j]))]; tr = 0.
        for j in list(pos):
            if j not in keep: cash += pos[j]; tr += pos[j]; del pos[j], cost[j]
        stop = set(); new = [j for j in np.nonzero(L_[i])[0] if j not in pos and not LUn[i][j] and np.isfinite(RT[i, j])]; N_ = max(len(keep) + len(new), 5)
        for j in keep: dl = tot / N_ - pos[j]; cash -= dl; tr += abs(dl); cost[j] *= (tot / N_) / pos[j]; pos[j] = tot / N_
        a = min(tot / N_, max(cash, 0) / max(len(new), 1))
        for j in new: pos[j] = cost[j] = a; cash -= a; tr += a
        cash -= tr * cs / 2; ex.append(sum(pos.values()) / tot)
        for j in pos:
            if kind != 'none' and (allx or not L_[i, j]):
                q = seg(i, j, kind, x); pos[j] *= 1 + np.nan_to_num(q[0])
                if q[2]: stop.add(j)
            else: pos[j] *= 1 + np.nan_to_num(RT[i, j])
        V_.append((cash + sum(pos.values())) / tot - 1)
    v = np.array(V_); Y = yr[st0:last + 1]; o = []
    for q in (Y <= 2015, Y > 2015): z = v[q]; c = np.cumprod(1 + z); g = c[-1] ** (12 / len(z)) - 1; dd = (c / np.maximum.accumulate(np.r_[1, c])[1:] - 1).min(); o.append(f'{g:.1%}／{dd:.1%}')
    return o, v
Y = yr[st0:last + 1]; o0, v0 = port2(lambda i, j, g: False); print('\n二、組合粗算（每月等權；年化／月底回撤 2005–15、2016–24）'); print('現行', o0)
for nm, rule in (('貼高全部續抱', F1_), ('已賺 ≥20% 且貼高', F2_)):
    for en, k, x in EX: o, v = port2(rule, k, x); yb = np.array([(v - v0)[Y == q].sum() for q in range(2005, 2025)]); z = WT @ yb / 20; print(f'{nm}・{en}', *o, f'每年 − 現行 {yb.mean() * 100:+.1f} [{np.percentile(z, 2.5) * 100:+.1f}, {np.percentile(z, 97.5) * 100:+.1f}] 勝 {(yb > 0).sum()}／20')
# --- ② 高點那天有沒有營收訊號
rda = np.array(rd); rows = []
for i in range(st0, last + 1):
    t = rd[i]
    for j in np.nonzero(near[i] & el[i] & np.isfinite(E50[i]))[0]:
        w = C_[max(t - 330, 0):t + 1, j]; ok_ = np.nonzero(np.isfinite(w))[0][-250:]; ww = w[ok_]; m = np.nanmax(ww); k = np.nonzero(ww >= m * (1 - 1e-6))[0][-1]; h = max(t - 330, 0) + ok_[k]; age = len(ww) - 1 - k
        q = np.searchsorted(rda, h, 'right') - 1; hs = bool(SGo[q, j]) if q >= 0 else np.nan
        rows.append((i, j, yr[i], bool(SGo[i, j]), bool(wr[i, j]), age, hs, q == i, E1[i, j], E50[i, j], R50[i, j], atr[t, j], i > 0 and bool(SGo[i - 1, j])))
Z = pd.DataFrame(rows, columns=['i', 'j', 'yr', 'sg', 'wr', 'age', 'hs', 'cur', 'e', 'e50', 'r', 'atr', 'prev']); Z['ln'] = np.log(Z.atr)
def cj(v, a, b=None):
    x = Z[v].to_numpy(float); yy = Z.yr.to_numpy() - 2005; f = lambda m: (np.bincount(yy[m & np.isfinite(x)], x[m & np.isfinite(x)], 20), np.bincount(yy[m & np.isfinite(x)], minlength=20)); s, c = f(a); e = s.sum() / c.sum(); z = WT @ s / np.maximum(WT @ c, 1)
    if b is not None: s, c = f(b); e -= s.sum() / c.sum(); z = z - WT @ s / np.maximum(WT @ c, 1)
    return f'{e * 100:+.2f} [{np.percentile(z, 2.5) * 100:+.2f}, {np.percentile(z, 97.5) * 100:+.2f}]'
def ln(nm, m): x = Z[m]; print(f'{nm}：{m.sum()} 筆；到換股 {cj("e", m)}；50 日 {cj("e50", m)}（{x.e50[x.yr <= 2015].mean() * 100:+.1f}／{x.e50[x.yr > 2015].mean() * 100:+.1f}）；左尾 {(x.r <= -.2).mean():.1%} 右尾 {(x.r >= .3).mean():.1%}；ATR {x.atr.median():.2%}；高點距今 中位 {x.age.median():.0f} 日')
B_ = lambda c: c.to_numpy().astype(bool); X1 = B_(Z.sg & Z.wr); hs = B_(Z.hs == True); cur = B_(Z.cur); print('\n三、X1 名單（奇數）：引用的 52 週高點，創高那天是否有營收訊號（用當時已知的訊號）'); ln('X1 全部', X1)
print(f'高點就在換股日當天（訊號必為本月）{(X1 & cur).sum() / X1.sum():.0%}'); ln('A 高點＝換股日當天', X1 & cur); ln('B 高點較早、創高時有訊號', X1 & ~cur & hs); ln('C 高點較早、創高時沒訊號', X1 & ~cur & ~hs); print('B − C 到換股', cj('e', X1 & ~cur & hs, X1 & ~cur & ~hs), '50 日', cj('e50', X1 & ~cur & hs, X1 & ~cur & ~hs)); print('A − C 50 日', cj('e50', X1 & cur, X1 & ~cur & ~hs))
for lo, hi in ((1, 5), (6, 20), (21, 60), (61, 250)): m = B_((Z.age >= lo) & (Z.age <= hi)); ln(f'  高點在 {lo}～{hi} 日前・有訊號', X1 & m & hs) if (X1 & m & hs).sum() >= 30 else None; ln(f'  高點在 {lo}～{hi} 日前・沒訊號', X1 & m & ~hs) if (X1 & m & ~hs).sum() >= 30 else None
pv = B_(Z.prev); print('把「上月也有訊號」分開（避免只是連續訊號的效果）：'); ln('  上月沒訊號（新訊號）', X1 & ~pv); ln('  上月有訊號', X1 & pv); print('  C 組中上月有訊號', (X1 & ~cur & ~hs & pv).sum(), '；B 組中上月沒訊號', (X1 & ~cur & hs & ~pv).sum())
F_ = B_(~Z.sg & Z.prev); print('\n四、續抱股（上月有、本月沒訊號、仍貼高）'); ln('全部', F_); ln('創高時有訊號', F_ & hs); ln('創高時沒訊號', F_ & ~hs); print('差 50 日', cj('e50', F_ & hs, F_ & ~hs), '到換股', cj('e', F_ & hs, F_ & ~hs)); N_ = B_(~Z.sg & ~Z.prev); print('本月、上月都沒訊號的貼高股：'); ln('  創高時有訊號', N_ & hs); ln('  創高時沒訊號', N_ & ~hs); print('  差 50 日', cj('e50', N_ & hs, N_ & ~hs))
