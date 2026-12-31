# 觀察 O-220 第七段（檢查上一段引出的問題；描述，不改判定）：照使用者 2026-12-31 帳戶規則重算搭配效果
#   期貨帳戶起始＝主策略 20%、不補錢；每月名目＝min(主策略 0.5 倍, 帳戶權益 3 倍)；成本每邊 0.15%；第二段的算法等於「主策略每天補錢／抽錢」，偏樂觀
#   ①從頭到尾一次 ②每個月初各開始一次、走 36 個月：帳戶最慘剩幾成 ③每年初把帳戶調回 20%（一年補一次）④同規則空台指期、放現金
#   保證金檢查：以收盤計，帳戶權益 ÷ 當時名目 < 維持率（股票期貨級距 1 維持 10.35%，為保守用 20%）＝追繳
from pathlib import Path
SRC = Path(__file__).with_name('weak_stocks_short_f.py').read_text(encoding='utf-8'); exec(SRC[:SRC.index('S = {')])
main = xs.reindex(days).fillna(0).to_numpy(); W2, W4 = Q.G3 & (Q.am > 2 / 3), Q.G4
def paths(m):
    o = []
    for a, b in zip(ts, ts[1:] + [None]):
        b = min(b if b is not None and b - a < 30 else a + 21, T - 2)
        if m is None: v = np.r_[TR[a + 1:b + 1] / TR[a], TR[b + 1] / TR[a]]
        else: j = Q.j[(Q.t == a) & m].to_numpy(); j = j[C_[a + 1, j] > 0]; P_ = pd.DataFrame(np.vstack([OA_[a + 1, j], C_[a + 1:b + 1, j], OA_[b + 1, j]])).ffill().to_numpy(); v = (P_ / P_[0]).mean(1)[1:]
        o.append((a + 1, b + 1, v))
    return o
def run(P, t0, t1, c, refill=False, w=.5, cap=3.):
    M = 1.; e = .2; tot = []; lo = 1.; mc = 0; yy = None; top = 0.; base0 = None; k = {a: (b, v) for a, b, v in P}; i = t0
    while i < t1:
        if i in k:
            b, v = k[i]; b = min(b, t1); y = days[i].year
            if refill and y != yy: s = M + e; top += max(s / 6 - e, 0); M, e = s * 5 / 6, s / 6
            yy = y; n = min(w * M, cap * max(e, 0)); e0 = e - n * c
            for d in range(i, b): M *= 1 + main[d]; q = v[d - i]; e = e0 - n * (q - 1); tot.append(M + e); mc += e < n * q * .2; lo = min(lo, e / .2)
            e -= n * c; i = b
        else: M *= 1 + main[i]; tot.append(M + e); i += 1
    return np.array(tot), e, M, lo, mc, top
st = ts[0] + 1; en = T - 3; en = min(en, int(np.nonzero(days <= '2024-11-22')[0][-1])); z = lambda t: np.diff(np.r_[1.2, t]) / np.r_[1.2, t[:-1]]
c0 = np.cumprod(1 + main[st:en]) + .2; print(f'放現金（不補）：夏普 {sh(z(c0)):.2f}／回撤 {md(z(c0)):.1f}%／年化 {an(z(c0)):+.1f}%；放現金（每年調回 20%）見下')
for nm, m, c in (('空 SP 反面（成交額前 1/3）', W2, .0015), ('空 SP 反面＋離高遠', W4, .0015), ('空台指期', None, .0002)):
    P = paths(m)
    for rf in (False, True):
        t, e, M, lo, mc, top = run(P, st, en, c, rf); r = z(t); y = days[st:en].year; print(f'{nm}｜{"每年初調回 20%" if rf else "不補錢"}：夏普 {sh(r):.2f}（{sh(r[y <= 2015]):.2f}／{sh(r[y > 2015]):.2f}）、回撤 {md(r):.1f}%、年化 {an(r):+.1f}%｜帳戶期末為起始的 {e / .2:.2f} 倍、最低 {lo:.0%}、追繳日 {mc}' + (f'、累計補錢 {top:.2f}（起始主策略＝1）' if rf else ''))
    L = [run(P, a + 1, min(a + 1 + 732, en), c)[3:5] for a in ts if a + 1 + 732 <= en]; L = np.array(L); print(f'   每個月初開始、走 3 年、不補錢（{len(L)} 個起點）：帳戶最低剩 中位 {np.median(L[:, 0]):.0%}、最慘 {L[:, 0].min():.0%}；曾追繳的起點 {(L[:, 1] > 0).mean():.0%}')
M = 1.; e = .2; t = []; yy = None
for i in range(st, en):
    if days[i].year != yy: s = M + e; M, e = s * 5 / 6, s / 6; yy = days[i].year
    M *= 1 + main[i]; t.append(M + e)
r = z(np.array(t)); y = days[st:en].year; print(f'放現金（每年初調回 20%）：夏普 {sh(r):.2f}（{sh(r[y <= 2015]):.2f}／{sh(r[y > 2015]):.2f}）、回撤 {md(r):.1f}%、年化 {an(r):+.1f}%')
print('\n名目縮小（第二段已列的 0.2／0.3 倍，帳戶每年初調回 20%；上限仍 3 倍）')
for nm, m in (('空 SP 反面（成交額前 1/3）', W2), ('空 SP 反面＋離高遠', W4)):
    P = paths(m)
    for w in (.2, .3): t, e, M, lo, mc, top = run(P, st, en, .0015, True, w); r = z(t); L = np.array([run(P, a + 1, min(a + 1 + 732, en), .0015, False, w)[3:5] for a in ts if a + 1 + 732 <= en]); print(f'  {nm} {w} 倍：夏普 {sh(r):.2f}（{sh(r[y <= 2015]):.2f}／{sh(r[y > 2015]):.2f}）、回撤 {md(r):.1f}%、年化 {an(r):+.1f}%、追繳日 {mc}｜不補錢走 3 年 帳戶最低剩 中位 {np.median(L[:, 0]):.0%}、最慘 {L[:, 0].min():.0%}、曾追繳 {(L[:, 1] > 0).mean():.0%}')
