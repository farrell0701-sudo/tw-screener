# O-222 補（看過第一段之後）：①波段切法獨立重算 ②原因：大盤大跌日 vs 大漲日，SP 反面有幾成股票同方向 ③放空時錯過最好幾天的影響
from pathlib import Path
SRC = Path(__file__).with_name('fall_fast_rise_slow.py').read_text(encoding='utf-8'); exec(SRC[:SRC.index("GR = {'加權報酬指數'")]); _, ok0 = basket(Q.G3); ok0 &= days <= '2024-11-22'
def zig2(p, th):   # 另寫：先找出所有轉折確認點，再回頭取極值
    piv = [0]; d = 0; ext = 0
    for i in range(1, len(p)):
        w = p[piv[-1]:i + 1]
        if d == 0:
            if p[i] / w.min() - 1 >= th: piv = [piv[-1] + int(w.argmin())]; d = 1
            elif p[i] / w.max() - 1 <= -th: piv = [piv[-1] + int(w.argmax())]; d = -1
        elif d == 1 and p[i] / w.max() - 1 <= -th: piv.append(piv[-1] + int(w.argmax())); d = -1
        elif d == -1 and p[i] / w.min() - 1 >= th: piv.append(piv[-1] + int(w.argmin())); d = 1
    return [(a, b, 1 if p[b] > p[a] else -1) for a, b in zip(piv[:-1], piv[1:])]
for n, r in (('加權報酬指數', mkd), ('SP 反面', basket(Q.G3)[0])):
    a = legtab(r, ok0, .1); z = zig; zig = zig2; b = legtab(r, ok0, .1); zig = z; print(f'① {n}：原 {len(a)} 段 {ratio(a):.2f}、重算 {len(b)} 段 {ratio(b):.2f}')
rt = np.full_like(C_, np.nan); rt[1:] = C_[1:] / C_[:-1] - 1; W = {k: np.full(T, np.nan) for k in ('dn', 'up', 'cd')}; B_ = {}
for g in ('G3', 'al'):
    dn, up = np.full(T, np.nan), np.full(T, np.nan)
    for a, b in zip(ts, ts[1:] + [None]):
        b = min(b if b is not None and b - a < 30 else a + 21, T - 2); j = Q.j[(Q.t == a) & Q[g]].to_numpy(); x = rt[a + 1:b + 1][:, j]; dn[a + 1:b + 1] = np.nanmean(x < 0, 1); up[a + 1:b + 1] = np.nanmean(x > 0, 1)
    B_[g] = (dn, up)
m = mkd[ok0]; lo, hi = np.percentile(m, [5, 95]); L5, H5 = ok0 & (mkd <= lo), ok0 & (mkd >= hi)
for g, n in (('G3', 'SP 反面'), ('al', '股池')): dn, up = B_[g]; r = basket(Q[g])[0]; print(f'② {n}：大盤最差 5% 天（平均 {mkd[L5].mean() * 100:+.1f}%）有 {np.nanmean(dn[L5]):.0%} 的股票下跌、整籃 {r[L5].mean() * 100:+.1f}%；大盤最好 5% 天（{mkd[H5].mean() * 100:+.1f}%）有 {np.nanmean(up[H5]):.0%} 上漲、整籃 {r[H5].mean() * 100:+.1f}%')
r = basket(Q.G3)[0]; x = -r[ok0]; n = len(x)
for k in (0, 10, 19, 38): y = x.copy(); y[np.argsort(-x)[:k]] = 0; print(f'③ 錯過最好 {k} 天（每年約 {k / (n / 244):.1f} 天）：每年 {y.sum() / n * 24400:+.1f}%')
nx = np.r_[mkd[1:], 0][ok0]; b = np.argsort(-x)[:38]; pv = pd.Series(mkd).rolling(20).sum().shift(1).to_numpy()[ok0]; print(f'   最好 38 天之前 20 天大盤平均 {np.nanmean(pv[b]) * 100:+.1f}%（平常 {np.nanmean(pv) * 100:+.1f}%）；其中前 20 天大盤在漲的占 {np.mean(pv[b] > 0):.0%}')
