"""O-205：小時 K × 60MA 二重確認（使用者規則 2026-12-28）：突破 60MA → 回到 60MA → 強勢反轉 K（長紅收盤吃掉前一根高點）才進場；空單對稱。只看 2017-05-15～2020-12-31
【看結果前寫定】（做多；做空鏡像）
 1 突破：前收 ≤ 前 MA、收盤 > MA、MA 向上 → 開始等待，最多 60 根；等待中收盤低於 MA 超過 1% 就取消。等待中再度穿越均線不重新起算。
 2 回測：突破之後的 K 棒最低價 ≤ MA×1.001；反轉 K 本身或前 2 根內要有碰到。
 3 反轉 K：收紅、收盤 > 前一根最高、實體 ≥ 前 20 根平均實體、收盤 > MA 且 ≤ MA×1.01、MA 向上 → 該根收盤進場。每次突破只進一次。
 出場 E1：小時收盤跌破 60MA（原規則）。E2：停損＝反轉 K 與前一根的最低點，停利＝同距離（1:1），1 分鐘 K 判斷先後，同分鐘算停損。
 檢查（每個 × E1、E2）：不要求長實體、實體 ≥1.5 倍、碰線放寬 0.3%、等待期 120 根。主 2 格＋檢查 8 格＝10 格。
 對照：①原規則 ②同樣狀態（收盤在 MA 上方 1% 內、MA 向上）隨機時間進場 300 次、同出場、同停損距離分布 → 反轉 K 有沒有額外價值。
 合格（使用者標準）：淨夏普 >1.5、與 X1＋SP 相關 <0.40、X1＋SP 最差 10% 週平均為正。
事前預期：筆數降到 60～150；E1 勝率 20～30%、淨夏普 0～0.6；E2 勝率 48～55%、淨夏普 −0.5～+0.5；會漏掉 2020-03 大空單的機率 60%。"""
import io, contextlib, warnings
warnings.filterwarnings('ignore'); s_ = open('txf_h60ma_winrate.py', encoding='utf-8').read().split("from scipy.stats")[0]
exec(s_); from scipy.stats import skew
ma = pd.Series(c).rolling(60).mean().to_numpy(); ha, la = K.ha.to_numpy(), K.la.to_numpy(); body = np.abs(c - oa); ab = pd.Series(body).rolling(20).mean().shift(1).to_numpy(); t0 = int(np.argmax(td >= np.datetime64(start)))
def signals(mult=1., tol=.001, wait=60):
    o = []
    for s in (1, -1):
        C, M_, H_, L_, O_ = s * c, s * ma, (ha if s > 0 else -la), (la if s > 0 else -ha), s * oa; st_ = None
        for t in range(62, N):
            if st_ is not None and (t - st_ > wait or C[t] < M_[t] - .01 * ma[t]): st_ = None
            if st_ is None:
                if C[t - 1] <= M_[t - 1] and C[t] > M_[t] > M_[t - 1]: st_ = t
                continue
            tch = any(L_[j] <= M_[j] + tol * ma[j] for j in range(max(st_ + 1, t - 2), t + 1))
            if tch and C[t] > O_[t] and C[t] > H_[t - 1] and body[t] >= mult * ab[t] and C[t] > M_[t] > M_[t - 1] and C[t] <= M_[t] + .01 * ma[t]:
                if t >= t0: o.append((t, s, (C[t] - min(L_[t], L_[t - 1])) / c[t]))
                st_ = None
    return sorted(o)
def trade(sig, ex, daily=True):
    out = []; nxt = -1; dv = np.zeros(len(u)) if daily else None
    for a, s, R in sig:
        if a <= nxt or a >= N - 2: continue
        i0 = be[a]; p = mc[i0]
        if ex == 'E1':
            q = np.nonzero(s * c[a + 1:] < s * ma[a + 1:])[0]; b = a + 1 + int(q[0]) if len(q) else N - 1; x1 = be[b]; g = s * (c[b] / p - 1)
        else:
            up, dn, op = (s * mh[i0 + 1:] if s > 0 else -ml[i0 + 1:]), (ml[i0 + 1:] if s > 0 else -mh[i0 + 1:]), s * mo[i0 + 1:]; W_ = min(len(up), 40000); h1, h2 = up[:W_] >= s * p + p * R, dn[:W_] <= s * p - p * R; k1, k2 = (int(z.argmax()) if z.any() else 10**9 for z in (h1, h2))
            if min(k1, k2) == 10**9: k = W_ - 1; g = s * (mc[i0 + 1 + k] / p - 1)
            elif k2 <= k1: k = k2; g = min(-R, (op[k] - s * p) / p)
            else: k = k1; g = max(R, (op[k] - s * p) / p)
            x1 = i0 + 1 + k; b = int(np.searchsorted(be, x1))
        cst = 2 * side[a] * (1 + cr[x1] - cr[i0]); out.append((a, b, s, g - cst, R)); nxt = b
        if daily: dv[i0:x1 + 1] += np.diff(np.r_[0, np.r_[0, s * (mc[i0 + 1:x1] / p - 1), g]]); dv[x1] -= cst
    return out, (pd.Series(dv).groupby(mtd).sum().reindex(D).fillna(0).to_numpy() if daily else None)
rng = np.random.default_rng(205); up_ = {s: np.array([t for t in range(max(t0, 62), N - 5) if s * c[t] > s * ma[t] > s * ma[t - 1] and s * (c[t] - ma[t]) <= .01 * ma[t]]) for s in (1, -1)}
rows = []; keep = {}
for nm, kw in (('主規則', {}), ('不要求長實體', dict(mult=0)), ('實體≥1.5倍', dict(mult=1.5)), ('碰線放寬0.3%', dict(tol=.003)), ('等待120根', dict(wait=120))):
    sg = signals(**kw); Rs = np.array([z[2] for z in sg]); ss = np.array([z[1] for z in sg])
    for ex in ('E1', 'E2'):
        tr, v = trade(sg, ex); keep[nm, ex] = (tr, v); r = np.array([z[3] for z in tr]) * 100; z0 = []
        for _ in range(300): z0.append(np.mean([z[3] for z in trade(sorted((int(rng.choice(up_[s])), int(s), R) for s, R in zip(ss, rng.permutation(Rs))), ex, False)[0]]) * 100)
        z0 = np.array(z0); rows.append(dict(規則=nm, 出場=ex, 筆=len(r), 勝率=(r > 0).mean() * 100, 賺均=r[r > 0].mean(), 賠均=r[r <= 0].mean(), 每筆淨=r.mean(), 隨機均=z0.mean(), 勝過隨機=(z0 < r.mean()).mean() * 100, 淨夏普=sh(v), 年化=ann(v) * 100, 回撤=mdd(v) * 100, 前半=sh(v[hf]), 後半=sh(v[~hf]), 去危機=sh(v[~cri]), 偏態=skew(r), 相關=np.corrcoef(v, B)[0, 1], 最差週=np.expm1(w(v)[worst]).mean() * 100))
pd.set_option('display.width', 280); pd.set_option('display.unicode.east_asian_width', True); print(pd.DataFrame(rows).round(2).to_string(index=False)); y = np.asarray(D.year)
for ex in ('E1', 'E2'):
    tr, v = keep['主規則', ex]; print(f'\n{ex} 分年', {int(a): f'{(np.prod(1 + v[y == a]) - 1) * 100:+.1f}%' for a in np.unique(y)}, '停損距離中位', f'{np.median([z[4] for z in tr]) * 100:.2f}%', '持有根數中位', np.median([z[1] - z[0] for z in tr]), '抱1～3根比例', f'{np.mean([z[1] - z[0] <= 3 for z in tr]):.0%}')
    for l, s in (('多', 1), ('空', -1)): r = np.array([z[3] for z in tr if z[2] == s]) * 100; print(f'  {l} {len(r)} 筆 勝率 {(r > 0).mean():.0%} 每筆 {r.mean():+.3f}% 合計 {r.sum():+.1f}% 最好 {r.max():+.1f}%')
    print('  最賺 4 筆', [(('多' if z[2] > 0 else '空'), str(K.te[z[0]])[:13], f'{z[3] * 100:+.1f}%') for z in sorted(tr, key=lambda z: -z[3])[:4]])
E1 = keep['主規則', 'E1'][0]; big = sorted(T, key=lambda z: -z[3])[:8]; print('\n原規則最賺 8 筆，新規則有沒有在同一段同方向進場：', [(str(K.te[z[0]])[:10], '多' if z[2] > 0 else '空', f'{z[3] * 100:.1f}%', next((f'有 {q[3] * 100:+.1f}%' for q in E1 if q[2] == z[2] and z[0] <= q[0] <= z[1]), '錯過')) for z in big])
z = E1[len(E1) // 2]; a = z[0]; f1 = K.f[a]; print('抽查', '多' if z[2] > 0 else '空', K.ts[a], '開高低收', [round(float(q[a] / f1)) for q in (oa, ha, la, c)], '前根高低', round(ha[a - 1] / f1), round(la[a - 1] / f1), 'MA', round(ma[a] / f1), f'{z[3] * 100:+.2f}%')
