# 觀察 O-120（奇數）：換股日時 X1 持股「仍貼高就續抱」。資料沿用 rev_signal_delay.py。月頻、換股日隔日開盤成交。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'rev_signal_delay.py'; src = f_.read_text(encoding='utf-8'); exec(src[:src.index("print(f'訊號（營收池")].replace('__file__', repr(str(f_))))
END = pd.Timestamp('2024-08-31'); Q = near & wr; L_ = s0 & Q                    # L_＝X1 名單
RT = np.full((n, d.N), np.nan); LUn = np.zeros((n, d.N), bool)                    # 第 i 期報酬（換股日隔日開盤 → 下次隔日開盤）
for i, t in enumerate(rd[:-1]): RT[i] = d.Ofill[rd[i + 1] + 1] / d.Ofill[t + 1] - 1; LUn[i] = d.LUL[t + 1]
last = max(i for i, t in enumerate(rd) if dates[t] <= END); bt = np.asarray(d.taiex_tr, float); ma = pd.Series(bt).rolling(200).mean().to_numpy(); bear = np.array([bt[t - 1] < ma[t - 1] for t in rd]); st0 = min(i for i in range(n) if yr[i] >= 2005)
# --- 一、逐檔：上期持有者在換股日的狀態 → 下一期、之後 50 日
rows = []
for i in range(st0 + 1, last + 1):
    p = np.nonzero(L_[i - 1] & np.isfinite(RT[i - 1]) & ~LUn[i - 1])[0]
    for j in p: g = RT[i - 1, j]; s = '仍在名單' if L_[i, j] else '營收訊號沒了、仍貼高' if near[i, j] else '已離高'; rows.append((yr[i], s, g, E1[i, j], RT[i, j], E50[i, j], R50[i, j]))
    for j in np.nonzero(L_[i] & ~L_[i - 1])[0]: rows.append((yr[i], '新進名單', np.nan, E1[i, j], RT[i, j], E50[i, j], R50[i, j]))
T = pd.DataFrame(rows, columns=['yr', 's', 'g', 'e', 'r', 'e50', 'r50'])
def ci(v, a, b=None):
    x = T[v].to_numpy(float); f = lambda m: (np.bincount(T.yr.to_numpy()[m & np.isfinite(x)] - 2005, x[m & np.isfinite(x)], 20), np.bincount(T.yr.to_numpy()[m & np.isfinite(x)] - 2005, minlength=20)); s, c = f(a); e = s.sum() / c.sum(); z = WT @ s / np.maximum(WT @ c, 1)
    if b is not None: s, c = f(b); e -= s.sum() / c.sum(); z = z - WT @ s / np.maximum(WT @ c, 1)
    return f'{e * 100:+.2f} [{np.percentile(z, 2.5) * 100:+.2f}, {np.percentile(z, 97.5) * 100:+.2f}]'
print('一、換股日各狀態（到下次換股的超額；50 日超額；50 日左右尾）'); K = {s: (T.s == s).to_numpy() for s in ('新進名單', '仍在名單', '營收訊號沒了、仍貼高', '已離高')}; H = K['營收訊號沒了、仍貼高']
def pr(nm, m): x = T[m]; print(f'{nm}：{m.sum()} 筆；下一期 {ci("e", m)}（{x.e[x.yr <= 2015].mean() * 100:+.1f}／{x.e[x.yr > 2015].mean() * 100:+.1f}）；50 日 {ci("e50", m)}；左尾 {(x.r50 <= -.2).mean():.1%} 右尾 {(x.r50 >= .3).mean():.1%}')
for s, m in K.items(): pr(s, m)
for nm, lo, hi in (('　仍貼高・上期賺 <10%', -9, .10), ('　仍貼高・上期賺 10～30%', .10, .30), ('　仍貼高・上期賺 ≥30%', .30, 99)): pr(nm, H & ((T.g >= lo) & (T.g < hi)).to_numpy())
print('新進 − 仍貼高（未扣成本）', ci('e', K['新進名單'], H), '；換股要多付來回成本 0.77 點（X1 設定 1.07）')
# --- 二、一路抱到離高（每月檢查）的整段報酬
def trips(rule):
    o = []; pos = {}
    for i in range(st0, last + 1):
        for j in list(pos):
            if not (L_[i, j] or rule(i, j, pos[j][1] / 1)): o.append((yr[pos[j][0]], pos[j][1] - 1 - COST, i - pos[j][0])); del pos[j]
        for j in np.nonzero(L_[i] & ~LUn[i] & np.isfinite(RT[i]))[0]: pos.setdefault(j, [i, 1.0])
        for j in list(pos): pos[j][1] *= 1 + np.nan_to_num(RT[i, j])
    return pd.DataFrame(o, columns=['yr', 'r', 'm'])
RULE = {'現行（掉出名單就賣）': lambda i, j, g: False, '仍貼高就續抱': lambda i, j, g: near[i, j], '仍貼高且已賺 ≥20% 才續抱': lambda i, j, g: near[i, j] and g >= 1.2, '離高 ≤10% 就續抱': lambda i, j, g: V[rd[i], j] and DH[rd[i], j] >= -.10}
print('\n二、每一筆（進場到出場、扣成本）')
for nm, f in RULE.items(): x = trips(f); s = x.r.sort_values(ascending=False); print(f'{nm}：{len(x)} 筆、平均抱 {x.m.mean():.1f} 月；平均 {x.r.mean():+.1%} 中位 {x.r.median():+.1%}；每持有月 {x.r.sum() / x.m.sum():+.2%}；≥+30% {(x.r >= .3).mean():.1%}、≥+50% {(x.r >= .5).mean():.1%}、≥+100% {(x.r >= 1).mean():.1%}；≤−20% {(x.r <= -.2).mean():.1%}；兩期每持有月 ' + '／'.join(f'{y.r.sum() / y.m.sum():+.2%}' for y in (x[x.yr <= 2015], x[x.yr > 2015])))
# --- 三、組合粗算：mode＝equal（每月全部拉回等權）／run（續抱者不減碼，新股用現金買）；cap＝檔數上限（新訊號優先或續抱優先）
def port(rule, mode='equal', cap=None, first='new', cs=.00535 * 2):
    cash, pos, cost, V_, ex, nn, tn = 1.0, {}, {}, [], [], [], []
    for i in range(st0, last + 1):
        tot = cash + sum(pos.values()); keep = [j for j in pos if L_[i, j] or rule(i, j, pos[j] / cost[j])]; new = [j for j in np.nonzero(L_[i])[0] if j not in pos and not LUn[i] [j] and np.isfinite(RT[i, j])]
        if cap: old = [j for j in keep if not L_[i, j]]; sig = [j for j in keep if L_[i, j]] + new; sig.sort(key=lambda j: -R4[rd[i], j]); q = (sig + old) if first == 'new' else ([j for j in keep] + [j for j in sig if j not in keep]); q = q[:cap]; keep = [j for j in keep if j in q]; new = [j for j in new if j in q]
        N_ = max(len(keep) + len(new), 5); tr = 0.
        for j in list(pos):
            if j not in keep: cash += pos[j]; tr += pos[j]; del pos[j], cost[j]
        if mode == 'equal':
            for j in keep: dlt = tot / N_ - pos[j]; cash -= dlt; tr += abs(dlt); cost[j] *= (tot / N_) / pos[j]; pos[j] = tot / N_
        a = min(tot / N_, max(cash, 0) / max(len(new), 1))
        for j in new: pos[j] = a; cost[j] = a; cash -= a; tr += a
        cash -= tr * cs / 2; ex.append(sum(pos.values()) / tot); nn.append(len(pos)); tn.append(tr / tot / 2)
        for j in pos: pos[j] *= 1 + np.nan_to_num(RT[i, j])
        V_.append((cash + sum(pos.values())) / tot - 1); port.mx = max(getattr(port, 'mx', 0), max(pos.values(), default=0) / tot)
    v, ex, nn, tn = map(np.array, (V_, ex, nn, tn)); Y = yr[st0:last + 1]; B_ = bear[st0:last + 1]; o = []
    for q in (Y <= 2015, Y > 2015): z = v[q]; c = np.cumprod(1 + z); y = c[-1] ** (12 / len(z)) - 1; dd = (c / np.maximum.accumulate(np.r_[1, c])[1:] - 1).min(); o.append(f'{y:.1%}／{dd:.1%}／{y / -dd:.2f}')
    return dict(前=o[0], 後=o[1], y2008=f'{np.prod(1 + v[Y == 2008]) - 1:+.1%}', 檔數=round(nn.mean(), 1), 曝險=f'{ex.mean():.0%}', 線下曝險=f'{ex[B_].mean():.0%}', 月換手=f'{tn.mean():.0%}'), v
print('\n三、組合粗算（奇數、1／max(n,5)、月底淨值；年化／回撤／比值；來回成本 1.07%）'); F0, F1_, F2_, F3_ = RULE.values(); out = {}
for nm, a in (('現行', (F0,)), ('仍貼高續抱・每月等權', (F1_,)), ('仍貼高續抱・不減碼', (F1_, 'run')), ('賺 ≥20% 才續抱・每月等權', (F2_,)), ('賺 ≥20% 才續抱・不減碼', (F2_, 'run')), ('固定 10 檔・現行', (F0, 'equal', 10)), ('固定 10 檔・續抱、新訊號優先', (F1_, 'equal', 10, 'new')), ('固定 10 檔・續抱優先', (F1_, 'equal', 10, 'old')), ('固定 10 檔・續抱優先不減碼', (F1_, 'run', 10, 'old'))): r, out[nm] = port(*a); print(nm, r)
b0 = out['現行']; Y = yr[st0:last + 1]
for nm, v in out.items():
    if nm != '現行': df = v - b0; yb = np.array([df[Y == y].sum() for y in range(2005, 2025)]); z = WT @ yb / 20; print(f'{nm} − 現行：每年 {yb.mean() * 100:+.1f} 點 [{np.percentile(z, 2.5) * 100:+.1f}, {np.percentile(z, 97.5) * 100:+.1f}]，勝 {np.mean(yb > 0) * 20:.0f}／20 年')
print('\n四、門檻高原（仍貼高且累積已賺 ≥ g 才續抱）與穩健性'); Yb = lambda v: np.array([(v - b0)[Y == y].sum() for y in range(2005, 2025)])
for mode in ('equal', 'run'):
    for g in (0., .10, .15, .20, .30, .50):
        r, v = port(lambda i, j, q, g=g: near[i, j] and q >= 1 + g, mode); yb = Yb(v); z = WT @ yb / 20; print({'equal': '每月等權', 'run': '不減碼'}[mode], f'g={g:.0%}', r['前'], r['後'], f"檔數 {r['檔數']} 線下曝險 {r['線下曝險']}", f'每年差 {yb.mean() * 100:+.1f} [{np.percentile(z, 2.5) * 100:+.1f}, {np.percentile(z, 97.5) * 100:+.1f}] 勝 {(yb > 0).sum()}／20')
for k in (.05, .08, .10, .15): r, v = port(lambda i, j, q, k=k: V[rd[i], j] and DH[rd[i], j] >= -k and q >= 1.2, 'equal'); yb = Yb(v); print(f'每月等權 賺≥20%、離高 ≤{k:.0%}', r['前'], r['後'], f'每年差 {yb.mean() * 100:+.1f} 勝 {(yb > 0).sum()}／20')
r, v = port(F2_, 'equal'); print('只換持有規則、不變減碼 → 逐年差（每月等權 賺≥20%）', {y: round(x * 100, 1) for y, x in zip(range(2005, 2025), Yb(v))})
# 續抱段本身：每一筆「多抱的月份」報酬，看集中度；同期對照＝當月新進名單平均
ext = []; pos = {}
for i in range(st0, last + 1):
    for j in list(pos):
        if L_[i, j]: continue
        if near[i, j] and pos[j] >= 1.2: ext.append((i, j, yr[i], RT[i, j], E1[i, j], np.nanmean(np.where(L_[i], E1[i], np.nan)), pos[j] - 1))
        else: del pos[j]
    for j in np.nonzero(L_[i] & ~LUn[i] & np.isfinite(RT[i]))[0]: pos.setdefault(j, 1.0)
    for j in list(pos): pos[j] *= 1 + np.nan_to_num(RT[i, j])
X = pd.DataFrame(ext, columns=['i', 'j', 'yr', 'r', 'e', 'ne', 'g']).dropna(subset=['e']); s = X.e.sort_values(ascending=False); print(f'\n多抱的月份：{len(X)} 個（{X.j.nunique()} 檔、{X.i.nunique()} 個月、每年 {len(X) / 20:.0f} 個）；月超額 平均 {X.e.mean():+.1%} 中位 {X.e.median():+.1%}；為正 {(X.e > 0).mean():.0%}；兩期 {X.e[X.yr <= 2015].mean():+.1%}（{(X.yr <= 2015).sum()}）／{X.e[X.yr > 2015].mean():+.1%}；去掉最好 5 個 {s.iloc[5:].mean():+.1%}、最好 10 個 {s.iloc[10:].mean():+.1%}；單月 ≤−15% {(X.r <= -.15).mean():.0%}、≥+20% {(X.r >= .2).mean():.0%}；同月 X1 名單平均 {X["ne"].mean():+.1%}')
yy_ = X.yr.to_numpy() - 2005; a_, c_ = np.bincount(yy_, X.e - X['ne'].fillna(0), 20), np.bincount(yy_, minlength=20); z = WT @ a_ / np.maximum(WT @ c_, 1); print(f'多抱 − 同月 X1 名單：{a_.sum() / c_.sum() * 100:+.1f} 點 [{np.percentile(z, 2.5) * 100:+.1f}, {np.percentile(z, 97.5) * 100:+.1f}]；逐年個數', dict(zip(*np.unique(X.yr, return_counts=True))))
print('累積賺幅分組：', {str(k): (len(q), f'{q.e.mean():+.1%}', f'中位 {q.e.median():+.1%}') for k, q in X.groupby(pd.cut(X.g, [.19, .3, .5, 99]))})
for nm, a in (('每月等權', 'equal'), ('不減碼', 'run')): port.mx = 0; port(F2_, a); print(f'單檔最大占比（賺≥20% 續抱、{nm}）{port.mx:.0%}')
