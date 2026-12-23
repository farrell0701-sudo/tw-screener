# 觀察 O-122（奇數）：價格對 52 週高點的反應——進場時的狀態，與買進後「連續 5 日在高點下」「站上後跌回」。沿用 x1_hold_near_high.py 的資料。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'x1_hold_near_high.py'; s_ = f_.read_text(encoding='utf-8'); exec(s_[:s_.index('# --- 一、逐檔')])
C_ = d.C; rows = []
for i in range(st0, last + 1):
    t = rd[i]
    for j in np.nonzero(near[i] & el[i] & np.isfinite(E50[i]))[0]:
        w = C_[max(t - 360, 0):t + 1, j]; w = w[np.isfinite(w)][-270:]
        if len(w) < 220: continue
        H0 = w[:-20].max(); u = w[-20:] > H0; k = np.nonzero(u)[0]
        if not u.any(): s = 'E 一直在高點下'
        elif not u[-1]: s = 'D 突破後跌回高點下'
        elif 19 - k[0] < 5: s = 'B 剛突破（5 日內）'
        elif u[-5:].all(): s = 'A 突破後站穩 ≥5 日'
        else: s = 'C 來回穿越、目前在上'
        hi = w[-250:]; age = len(hi) - 1 - np.nonzero(hi >= hi.max() * (1 - 1e-6))[0][-1]
        rows.append((i, j, yr[i], bool(SGo[i, j]), bool(wr[i, j]), i > 0 and bool(SGo[i - 1, j]), s, age, int((~u)[::-1].argmin()) if u.any() else 20, E1[i, j], E50[i, j], R50[i, j], atr[t, j], w[-1] / H0 - 1))
Z = pd.DataFrame(rows, columns=['i', 'j', 'yr', 'sg', 'wr', 'pv', 's', 'age', 'below', 'e', 'e50', 'r', 'atr', 'dist'])
def ci(D, v, a, b=None):
    x, yy = D[v].to_numpy(float), D.yr.to_numpy() - 2005; g = np.isfinite(x); f = lambda m: (np.bincount(yy[m & g], x[m & g], 20), np.bincount(yy[m & g], minlength=20)); s, c = f(np.asarray(a)); e = s.sum() / c.sum(); z = WT @ s / np.maximum(WT @ c, 1)
    if b is not None: s, c = f(np.asarray(b)); e -= s.sum() / c.sum(); z = z - WT @ s / np.maximum(WT @ c, 1)
    return f'{e * 100:+.2f} [{np.percentile(z, 2.5) * 100:+.2f}, {np.percentile(z, 97.5) * 100:+.2f}]'
def ln(nm, m, base): x = Z[m]; print(f'  {nm}：{m.sum()} 筆（{m.sum() / base.sum():.0%}）；到換股 {ci(Z, "e", m)}；50 日 {ci(Z, "e50", m)}（{x.e50[x.yr <= 2015].mean() * 100:+.1f}／{x.e50[x.yr > 2015].mean() * 100:+.1f}）；左尾 {(x.r <= -.2).mean():.1%} 右尾 {(x.r >= .3).mean():.1%}；ATR {x.atr.median():.2%}')
B = lambda c: c.to_numpy().astype(bool); G = {'X1 名單': B(Z.sg & Z.wr), '續抱股（上月有、本月沒訊號、仍貼高）': B(~Z.sg & Z.pv), '沒營收訊號的貼高股': B(~Z.sg & ~Z.pv)}; ST = sorted(Z.s.unique())
print('一、換股日當天，價格對高點的反應')
for nm, m in G.items():
    print(nm)
    for s in ST: ln(s, m & B(Z.s == s), m)
    a, dd, ee = (m & B(Z.s == s) for s in (ST[0], ST[3], ST[4])); print('   D 跌回 − A 站穩', ci(Z, 'e50', dd, a), '；E 一直在下 − A 站穩', ci(Z, 'e50', ee, a), '；D − E', ci(Z, 'e50', dd, ee))
X = G['X1 名單']; print('X1 名單：離最近 52 週高點的天數（連續幾天在高點下）'); 
for lo, hi in ((0, 0), (1, 4), (5, 9), (10, 19), (20, 250)): ln(f'{lo}～{hi} 日', X & B((Z.age >= lo) & (Z.age <= hi)), X)
print('   ≥5 日 − <5 日', ci(Z, 'e50', X & B(Z.age >= 5), X & B(Z.age < 5)), '到換股', ci(Z, 'e', X & B(Z.age >= 5), X & B(Z.age < 5)))
# --- 二、買進後的反應：參考線＝換股日當天的 52 週最高收盤
F20 = wb._fwd(20); u20, u50 = {}, {}
def base(F, t, c):
    if t not in c: c[t] = np.nanmean(F[t, um[t]])
    return c[t]
ev, nx = [], []
for i in range(st0, last + 1):
    t, te = rd[i], rd[i + 1]
    for j in np.nonzero(L_[i] & ~LUn[i] & np.isfinite(RT[i]))[0]:
        H = np.nanmax(C_[max(t - 249, 0):t + 1, j]); c = pd.Series(C_[t + 1:te + 1, j]).ffill().bfill().to_numpy(); u = c > H; full = RT[i, j]
        k1 = next((k for k in range(4, len(c)) if not u[k - 4:k + 1].any()), None); k2 = next((k for k in range(1, len(c)) if u[k - 1] and not u[k]), None); k3 = next((k for k in range(4, len(c)) if u[k - 4:k + 1].all()), None); k4 = next((k for k in range(2, len(c)) if k2 is not None and k > k2 and u[k]), None)
        for nm, k in (('買後連續 5 日在高點下', k1), ('站上後跌回（第一天）', k2), ('連續 5 日站在高點上', k3), ('跌回後又站上', k4)):
            if k is None or t + 1 + k >= te: continue
            s = t + 1 + k; p = d.Ofill[s + 1, j]; 
            if dates[s] > END or not np.isfinite(p): continue
            ev.append((nm, i, yr[i], k + 1, p / d.Ofill[t + 1, j] - 1, d.Ofill[te + 1, j] / p - 1, F20[s, j] - base(F20, s, u20), F50[s, j] - base(F50, s, u50), F50[s, j] - COST, full))
        nx.append((i, yr[i], full))
V_ = pd.DataFrame(ev, columns=['s', 'i', 'yr', 'k', 'sofar', 'rest', 'e20', 'e50', 'r', 'full']); N = len(nx); print(f'\n二、買進後（X1 名單 {N} 筆；事件隔日開盤起算）')
for nm in ('連續 5 日站在高點上', '買後連續 5 日在高點下', '站上後跌回（第一天）', '跌回後又站上'):
    m = B(V_.s == nm); x = V_[m]; print(f'  {nm}：{m.sum()} 筆（{m.sum() / N:.0%}）、第 {x.k.median():.0f} 日；當時損益 {x.sofar.mean():+.1%}；事件後到換股 {x.rest.mean():+.2%}（中位 {x.rest.median():+.1%}）；之後 20 日超額 {ci(V_, "e20", m)}；50 日 {ci(V_, "e50", m)}（{x.e50[x.yr <= 2015].mean() * 100:+.1f}／{x.e50[x.yr > 2015].mean() * 100:+.1f}）；左尾 {(x.r <= -.2).mean():.1%} 右尾 {(x.r >= .3).mean():.1%}')
a, b, c = (B(V_.s == n) for n in ('連續 5 日站在高點上', '買後連續 5 日在高點下', '站上後跌回（第一天）')); print('  在下 5 日 − 在上 5 日：20 日', ci(V_, 'e20', b, a), '50 日', ci(V_, 'e50', b, a)); print('  跌回 − 在上 5 日：20 日', ci(V_, 'e20', c, a), '50 日', ci(V_, 'e50', c, a))
for nm in ('買後連續 5 日在高點下', '站上後跌回（第一天）'): x = V_[V_.s == nm]; print(f'  若「{nm}」就賣、現金等到換股：該筆省下／少賺 {-x.rest.mean():+.2%}；攤到全部 X1 每期 {-x.rest.sum() / N:+.2%}；兩期 {-x.rest[x.yr <= 2015].mean():+.2%}／{-x.rest[x.yr > 2015].mean():+.2%}')
