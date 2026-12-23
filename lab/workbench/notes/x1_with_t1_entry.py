# 觀察 O-125（奇數）：X1 的營收股改用 T1 的進場結構（等突破才買），賣出照 X1（換股日不在名單就賣）。同一個逐日模擬器比較，無隨機路徑。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'x1_hold_near_high.py'; s_ = f_.read_text(encoding='utf-8'); exec(s_[:s_.index('# --- 一、逐檔')])
EV1, EV2 = (np.asarray(B.F[k], bool) for k in ('EV1', 'EV2')); C_ = d.C; O_ = d.O; Of = d.Ofill; Cf = pd.DataFrame(C_).ffill().to_numpy(); hh = pd.DataFrame(C_).rolling(20, min_periods=15).max().shift(1).to_numpy(); LU = d.LUL
EVS = {'布林突破': EV1, '整理突破': EV2, '布林或整理': EV1 | EV2, '創 20 日新高': C_ > hh}; Lk = [i for i in range(st0, last + 1)]
buyable = lambda s, j: np.isfinite(O_[s, j]) and not LU[s, j]
def trig(i, j, E):
    """換股日收盤起，第一個突破日 t → t+1 開盤可買；回傳進場日 s（索引），沒有則 None"""
    for t in range(rd[i], rd[i + 1]):
        if E[t, j] and V[t, j] and buyable(t + 1, j): return t + 1
    return None
print('一、X1 名單逐檔：等突破才買，錯過了什麼（到下次換股日隔日開盤；新進名單）')
base = []
for i in Lk:
    for j in np.nonzero(L_[i] & ~LUn[i] & np.isfinite(RT[i]))[0]: base.append((i, j, yr[i], RT[i, j]))
b = pd.DataFrame(base, columns=['i', 'j', 'yr', 'r']); print(f'直接買：{len(b)} 筆，平均 {b.r.mean():+.2%}、中位 {b.r.median():+.2%}、≥+20% {(b.r >= .2).mean():.1%}、≤−10% {(b.r <= -.1).mean():.1%}')
for nm, E in EVS.items():
    s = [trig(i, j, E) for i, j in zip(b.i, b.j)]; h = np.array([x is not None for x in s]); w = np.array([Of[x, j] / Of[rd[i] + 1, j] - 1 if x else np.nan for x, i, j in zip(s, b.i, b.j)]); a = np.array([Of[rd[i + 1] + 1, j] / Of[x, j] - 1 if x else np.nan for x, i, j in zip(s, b.i, b.j)]); dl = np.array([x - rd[i] if x else np.nan for x, i in zip(s, b.i)]); y = b.yr.to_numpy()
    print(f'{nm}：有突破 {h.mean():.0%}（換股日當天就突破 {np.mean(dl[h] == 1):.0%}、中位第 {np.nanmedian(dl):.0f} 日）；等待期間已漲 {np.nanmean(w):+.2%}；突破後到換股 {np.nanmean(a):+.2%}（{np.nanmean(a[y <= 2015]):+.2%}／{np.nanmean(a[y > 2015]):+.2%}）；同一批若換股日直接買 {b.r[h].mean():+.2%}；沒突破者（不會買）{b.r[~h].mean():+.2%}；每持有日 {np.nansum(a) / np.nansum([rd[i + 1] + 1 - x for x, i in zip(s, b.i) if x]) * 1e4:.0f} bp vs 直接買 {b.r.sum() / np.sum([rd[i + 1] - rd[i] for i in b.i]) * 1e4:.0f} bp')
CS = .00535                                                                # 單邊平均成本（來回 1.07%）
def port(mode, E=None, slots=None):
    """mode：x1＝換股日全買；wait＝名單內等突破；half＝先一半、突破再一半；pool＝營收池貼高突破（固定名額）"""
    T0, T9 = rd[st0] + 1, rd[last + 1] + 1; cash, sh = 1.0, {}; eq, ex = [], []; nb = 0
    for i in Lk:
        a, z = rd[i] + 1, rd[i + 1] + 1; tgt = set(np.nonzero(L_[i])[0]); val = lambda t, P: sum(q * P[t, j] for j, q in sh.items()); E0 = cash + val(a, Of); w = 1 / slots if slots else 1 / max(len(tgt), 5); todo = {}
        for j in list(sh):
            if j not in tgt: cash += sh[j] * Of[a, j] * (1 - CS); del sh[j]
        full = {j: w for j in tgt}
        for j in list(sh):                                                    # 續抱者拉回目標
            g = full[j] * E0; cur = sh[j] * Of[a, j]
            if mode == 'pool' and cur <= g: continue
            if mode == 'half' and cur < g: continue
            dv = g - cur; cash -= dv + abs(dv) * CS; sh[j] = g / Of[a, j]
        for j in tgt:
            if j in sh: continue
            if mode == 'x1' and buyable(a, j): todo.setdefault(a, []).append((j, w))
            elif mode in ('wait', 'half'):
                if mode == 'half' and buyable(a, j): todo.setdefault(a, []).append((j, w / 2))
                s = trig(i, j, E)
                if s is not None and s < z: todo.setdefault(s, []).append((j, w if mode == 'wait' else w / 2))
        if mode == 'pool':
            for t in range(rd[i], z - 1):
                for j in np.nonzero(E[t] & SGo[i] & V[t] & (DH[t] >= -.05))[0]:
                    if buyable(t + 1, j): todo.setdefault(t + 1, []).append((j, w))
        for t in range(a, z):
            for j, q in sorted(todo.get(t, []), key=lambda u: -np.nan_to_num(R4[rd[i], u[0]])):
                if mode == 'pool' and (j in sh or len(sh) >= slots): continue
                v = min(q * (cash + val(t, Of)), cash / (1 + CS))
                if v <= 1e-6: continue
                sh[j] = sh.get(j, 0) + v / Of[t, j]; cash -= v * (1 + CS); nb += 1
            m = val(t, Cf); eq.append(cash + m); ex.append(m / (cash + m))
    r = np.array(eq); r = np.r_[r[0], r[1:] / r[:-1]] - 1; ds = dates[T0:T0 + len(r)]; q1 = np.asarray(ds < pd.Timestamp('2016-01-01')); o = []
    for q in (q1, ~q1): x = r[q]; c = np.cumprod(1 + x); g = c[-1] ** (252 / len(x)) - 1; dd = (c / np.maximum.accumulate(np.r_[1, c])[1:] - 1).min(); o += [g, dd, g / -dd, x.std() * 252 ** .5, np.mean(np.array(ex)[q])]
    return o, r, ds, nb / 19.6
fm = lambda o: f'{o[0]:.1%}／{o[1]:.1%}／{o[2]:.2f}（波動 {o[3]:.0%}、曝險 {o[4]:.0%}）｜{o[5]:.1%}／{o[6]:.1%}／{o[7]:.2f}（{o[8]:.0%}、{o[9]:.0%}）'
print('\n二、組合（逐日、來回成本 1.07%；年化／回撤／Calmar 2005–15｜2016–24）'); R0 = port('x1'); print('X1 現行', fm(R0[0]), f'每年買 {R0[3]:.0f} 次'); r0, ds = R0[1], R0[2]
def scaled(k):
    o = []; q1 = np.asarray(ds < pd.Timestamp('2016-01-01'))
    for q, w in zip((q1, ~q1), k): x = r0[q] * w; c = np.cumprod(1 + x); g = c[-1] ** (252 / len(x)) - 1; dd = (c / np.maximum.accumulate(np.r_[1, c])[1:] - 1).min(); o.append(f'{g:.1%}／{dd:.1%}／{g / -dd:.2f}')
    return '｜'.join(o)
yb = np.asarray(ds.year); mo = ds.to_period('M'); mr = lambda r: pd.Series(np.log1p(r)).groupby(mo).sum()
for nm, mode, sl in (('名單內等突破才買', 'wait', None), ('換股日買一半、突破再買一半', 'half', None), ('營收池貼高＋突破（10 檔）', 'pool', 10), ('營收池貼高＋突破（5 檔）', 'pool', 5)):
    for en, E in EVS.items():
        o, r, _, k = port(mode, E, sl); df = np.array([(r - r0)[yb == y].sum() for y in range(2005, 2025)]); zz = WT @ df / 20; print(f'{nm}・{en}', fm(o), f'每年買 {k:.0f} 次；同曝險的 X1（混現金）{scaled((o[4] / R0[0][4], o[9] / R0[0][9]))}；每年 − X1 {df.mean() * 100:+.1f} 點 [{np.percentile(zz, 2.5) * 100:+.1f}, {np.percentile(zz, 97.5) * 100:+.1f}]；日相關 {np.corrcoef(r, r0)[0, 1]:.2f}')
print('\n三、高原：名單內等「創 N 日收盤新高」才買'); SV = {}
for N in (5, 10, 15, 20, 30, 40, 60):
    E = C_ > pd.DataFrame(C_).rolling(N, min_periods=int(N * .75)).max().shift(1).to_numpy(); o, r, _, k = port('wait', E); SV[N] = r; df = np.array([(r - r0)[yb == y].sum() for y in range(2005, 2025)]); zz = WT @ df / 20; print(f'N={N}', fm(o), f'同曝險 X1 {scaled((o[4] / R0[0][4], o[9] / R0[0][9]))}；每年 − X1 {df.mean() * 100:+.1f} [{np.percentile(zz, 2.5) * 100:+.1f}, {np.percentile(zz, 97.5) * 100:+.1f}]')
# 只在換股日當天判斷（不等）：當天就創新高才買 vs 名單其餘
E = C_ > hh; tr = {i: np.array([E[rd[i], j] for j in np.nonzero(L_[i])[0]]) for i in Lk}; x = pd.DataFrame([(yr[i], RT[i, j], bool(E[rd[i], j]), E1[i, j], E50[i, j]) for i in Lk for j in np.nonzero(L_[i] & ~LUn[i] & np.isfinite(RT[i]))[0]], columns=['yr', 'r', 'h', 'e', 'e50'])
for v, n in ((True, '換股日當天創 20 日新高'), (False, '當天沒有')): q = x[x.h == v]; print(f'{n}：{len(q)} 筆（{len(q) / len(x):.0%}）；到換股 {q.r.mean():+.2%}（{q.r[q.yr <= 2015].mean():+.2%}／{q.r[q.yr > 2015].mean():+.2%}）、超額 {q.e.mean() * 100:+.2f}；50 日超額 {q.e50.mean() * 100:+.2f}；到換股 ≤−10% {(q.r <= -.1).mean():.1%} ≥+20% {(q.r >= .2).mean():.1%}')
r = SV[20]; an = lambda z: {int(y): round(float(np.prod(1 + z[yb == y]) - 1) * 100) for y in np.unique(yb)}; print('逐年 % X1', an(r0)); print('逐年 % 等 20 日新高', an(r))
qb = np.arange(len(r0)) // 60; g9 = np.random.default_rng(3); q1 = np.asarray(ds < pd.Timestamp('2016-01-01')); cal = lambda z: (lambda w: (w[-1] ** (252 / len(w)) - 1) / -min((w / np.maximum.accumulate(np.r_[1, w])[1:] - 1).min(), -1e-9))(np.cumprod(1 + z))
for nm, per_ in (('2005–15', q1), ('2016–24', ~q1)): bl = np.unique(qb[per_]); o = [(lambda i: cal(r[i]) - cal(r0[i]))(np.concatenate([np.nonzero(qb == k)[0] for k in g9.choice(bl, len(bl))])) for _ in range(1000)]; print(nm, f'等 20 日新高 Calmar 較高的機率 {np.mean(np.array(o) > 0):.0%}')
