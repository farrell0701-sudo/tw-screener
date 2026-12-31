"""O-218：15 分 K「突破前 N 天高低點」順勢（唐奇安通道）——A 多空都做（獨立賺錢，主目標）、B 只做空（避險，本金 ≤ 主策略 20%）
使用者 2026-12-31 同意標準與規則（草案 lab/registry/drafts/txf_trend_AB.md）。
【執行前覆盤，寫於看任何結果之前】
查舊：O-202／O-203（小時 K 60MA 順勢 淨夏普 0.48；空單像崩跌保險）、O-215（盤整突破抱 5 根）、O-216（15 分 K 創五日新高 +0.06～0.08%，2011～2016 不重現）、M-464／M-465（日線趨勢不勝一直做多）。唐奇安通道沒測過。
規則（寫死）：15 分 K；一天＝76 根（2011～2016 只有日盤，一天＝20 根）。
  進場：收盤 > 前 N 天（不含本根）最高價 → 下一分鐘開盤做多；收盤 < 前 N 天最低價 → 做空。N＝1、2、3。空手才進場；反向突破時先出再反手。
  出場甲：收盤反向穿越前 N/2 天的極值；出場乙：收盤從進場後最好收盤價回吐 ≥ 前 5 天的平均日振幅（進場當時固定）。都是下一分鐘開盤成交。
  可留倉過夜；換月照同合約等比還原，持倉過換月多收一次來回成本。
成本：每邊 1.8 點＋期交稅十萬分之二；敏感度：每邊滑價改 3 點。
帳戶：名目＝主策略 0.5 倍、帳戶本金＝主策略 20%（起始槓桿 2.5、硬上限 3）；爆倉用 1 分鐘高低價（txf_margin）。
A 標準：①淨夏普 >1.5 ②與 X1＋SP 日相關 <0.40 ③X1＋SP 最差 10% 週平均 >0；另需 前後半皆正、6 組最大值勝過 95% 隨機平移、2011～2016 淨夏普 >0、不爆倉。
B 標準（對照＝主策略 100＋現金 20）：①回撤淺 ≥3 點 ②夏普 ≥ 放現金 −0.05 ③去 2020-02～04 仍淺 ≥2 點 ④平常年（X1＋SP 當年回撤 <10%）平均成本 ≤3%／年 ⑤2011～2016 回撤不比放現金深 ⑥不爆倉。
比較：同樣總資金 120。不挑事後最好的一組當結論：報 6 組全部；若多組過，選中間參數（N＝2）優先。
資料：探索 2017-05-15～2020-12-31；重現 2011～2016 日盤；2021 年起不讀。
事前預期：A 全過 4%、最好一組淨夏普 0.3～0.8；B 至少一組全過 25%；只做空在 2017、2019 賠；2011～2016 至少一半組別為負。"""
import numpy as np, pandas as pd, sys; from itertools import groupby; from numba import njit
from txf_h1_shapes import data; from txf_h1_engulf import LAB; import txf_margin as mg
@njit(cache=True)
def rule(C, hiN, loN, hiX, loX, adr, ok, mode):
    n = len(C); pos = 0; best = 0.; w = 0.; out = []; e = -1
    for t in range(n - 2):
        if not ok[t]: continue
        c = C[t]; new = pos
        if pos != 0:
            best = max(best, c) if pos > 0 else min(best, c)
            if mode == 0:
                if (pos > 0 and c < loX[t]) or (pos < 0 and c > hiX[t]): new = 0
            elif (pos > 0 and best - c >= w) or (pos < 0 and c - best >= w): new = 0
        if new <= 0 and c > hiN[t]: new = 1
        elif new >= 0 and c < loN[t]: new = -1
        if new != pos:
            if pos != 0: out.append((e, t, pos))
            if new != 0: e = t; best = c; w = adr[t]
            pos = new
    if pos != 0: out.append((e, n - 2, pos))
    return out
def build(w):
    D = data(w, 15); day = 76 if w == 'all' else 20; H, L = pd.Series(D['H']), pd.Series(D['L']); bd = D['bd']; dr = (H.groupby(bd).max() - L.groupby(bd).min()).rolling(5).mean().shift(1); D['adr'] = dr.reindex(bd).to_numpy(); D['day'] = day; D['hl'] = {k: (H.rolling(k).max().shift(1).to_numpy(), L.rolling(k).min().shift(1).to_numpy()) for k in {day // 2, day, day * 3 // 2, day * 2, day * 3}}; ok = np.isfinite(D['adr']) & np.isfinite(D['hl'][day * 3][0]); D['ok'] = ok
    fd = pd.Series(D['f'][D['bs']]).groupby(bd).first().to_numpy(); D['roll'] = np.r_[False, np.abs(np.diff(fd)) > 1e-12]; D['last'] = np.r_[np.nonzero(np.diff(D['d']))[0], len(D['d']) - 1]; return D
def trades(D, N, mode, slip=1.):
    k = D['day']; T = rule(D['C'], *D['hl'][k * N], *D['hl'][k * N // 2], D['adr'], D['ok'], mode); mo, mh, ml, mc = D['M']; r = []; pn = np.zeros((2, len(D['days']))); ps = np.zeros(len(D['C']))
    for a, b, sd in T:
        i, j = D['be'][a] + 1, D['be'][b] + 1; p, q = mo[i], mo[j]; di, dj = D['d'][i], D['d'][j]; c1 = lambda m: (.8 + slip) / (mo[m] / D['f'][m]) + 2e-5; rl = [x for x in range(di + 1, dj + 1) if D['roll'][x]]; cin, cout = c1(i), c1(j); s = 0 if sd > 0 else 1; mk = p
        for x in range(di, dj + 1):
            z = q if x == dj else mc[D['last'][x]]; pn[s, x] += sd * (z - mk) / p; mk = z
            if x in rl: pn[s, x] -= 2 * c1(D['last'][x])
        pn[s, di] -= cin; pn[s, dj] -= cout; cost = cin + cout + sum(2 * c1(D['last'][x]) for x in rl); adv = ml[i:j].min() if sd > 0 else mh[i:j].max(); r.append((sd, D['days'][di], D['days'][dj], min(sd * (adv / p - 1), 0) - cin, sd * (q / p - 1) - cost, (j - i) / 60, sd * (q / p - 1))); ps[a + 1:b + 1] = sd
    return pd.DataFrame(r, columns=['sd', 'd0', 'd1', 'w', 'r', 'hold', 'g']), pn, ps
sh = lambda v: v.mean() / v.std() * 246 ** .5 if v.std() > 0 else np.nan; eq = lambda v: np.cumprod(1 + v); mdd = lambda v: (eq(v) / np.maximum.accumulate(np.r_[1, eq(v)])[1:] - 1).min() * 100; ann = lambda v: (eq(v)[-1] ** (246 / len(v)) - 1) * 100
def streak(r): return max([len(list(g)) for k, g in groupby((np.asarray(r) <= 0).tolist()) if k] or [0])
if __name__ == '__main__':
    pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 240); X = pd.read_pickle(LAB / 'cache/x1sp_daily.pkl')['組合']; rng = np.random.default_rng(218); RU = [(N, m) for N in (1, 2, 3) for m in (0, 1)]; nm = lambda N, m: f'{N}天-{"甲反向" if m == 0 else "乙回吐"}'; ST = {}; KEEP = {}
    for w, lab, cut in (('all', '主 2017-05～2020 全日盤', '2019-01-01'), ('day', '重現 2011～2016 日盤', '2014-01-01')):
        D = build(w); dy = D['days']; s0 = 10; use = np.arange(len(dy)) >= s0; bx = X.reindex(dy).fillna(0).to_numpy()[use]; dd = dy[use]; wk = pd.Series(dd).dt.to_period('W').astype(str).to_numpy(); W = lambda v: pd.Series(v).groupby(wk).sum(); bw = W(bx); wo = bw <= bw.quantile(.1); hf = np.asarray(dd < cut); cri = np.asarray((dd >= '2020-02-01') & (dd <= '2020-04-30')); y = dd.year.to_numpy(); br = np.r_[0, D['C'][1:] / D['C'][:-1] - 1]; al = pd.Series(br).groupby(D['bd']).sum().to_numpy()[use]
        print(f'\n######## {lab}｜{len(dd)} 日｜一直做多：夏普 {sh(al):.2f}、年化 {ann(al):.1f}%、回撤 {mdd(al):.1f}%'); RA, RB, PS = [], [], []
        for N, m in RU:
            Q, pn, ps = trades(D, N, m); Q3, p3, _ = trades(D, N, m, 3.); A, B_ = pn.sum(0)[use], pn[1][use]; PS.append(ps); KEEP[w, N, m] = (Q, pn[:, use], dd, bx); q = Q.r * 100; net = A
            RA.append(dict(規則=nm(N, m), 筆=len(Q), 年筆=len(Q) / len(dd) * 246, 勝率=(q > 0).mean() * 100, 賺均=q[q > 0].mean(), 賠均=q[q <= 0].mean(), 連賠=streak(q), 抱時=Q.hold.median(), 毛夏普=sh(A) + (Q.g - Q.r).sum() / len(dd) / A.std() * 246 ** .5, 淨夏普=sh(A), 滑價3點=sh(p3.sum(0)[use]), 年化=ann(A), 回撤=mdd(A), 前半=sh(A[hf]), 後半=sh(A[~hf]), 去疫情=sh(A[~cri]), 相關=np.corrcoef(A, bx)[0, 1], 最差週=W(A)[wo].mean() * 100, 去好5筆=q.sum() - q.nlargest(5).sum(), 合計=q.sum(), 多夏普=sh(pn[0][use]), 空夏普=sh(B_)))
            S = Q[Q.sd < 0].reset_index(drop=True); tot = lambda v: (bx + .5 * v) / 1.2; ddy = {int(a): mdd(bx[y == a]) for a in np.unique(y)}; nor = [a for a in ddy if ddy[a] > -10]; yb = {int(a): B_[y == a].sum() * 50 for a in np.unique(y)}
            for tag, v, q_ in (('B只做空', B_, S), ('A多空', A, Q)):
                f = mg.fixed(q_, .5, .2); RB.append(dict(規則=nm(N, m), 型=tag, 回撤=mdd(tot(v)), 夏普=sh(tot(v)), 年化=ann(tot(v)), 去疫情回撤=mdd(tot(v)[~cri]), 去疫情夏普=sh(tot(v)[~cri]), 平常年成本=np.mean([v[y == a].sum() * 50 for a in nor]) if nor else np.nan, 最多賠=f[0] * 100, 需本金=f[1] * 100, 最低剩=mg.lowest(q_, 2.5) * 100, 筆=len(q_), 連賠=streak(q_.r), **{str(k)[2:]: round(v[y == k].sum() * 50, 1) for k in np.unique(y)}))
        # 運氣：部位整段平移，6 組取最大淨夏普（成本不變）
        PS = np.array(PS); cst = [KEEP[w, *r][0] for r in RU]; cd = [np.zeros(len(dy)) for _ in RU]; dix = {d: i for i, d in enumerate(dy)}
        for c, Q in zip(cd, cst): np.add.at(c, [dix[d] for d in Q.d0], (Q.g - Q.r).to_numpy())
        sr = lambda P_: np.array([sh((np.bincount(D['bd'], p * br, len(dy)) - c)[use]) for p, c in zip(P_, cd)]); real = sr(PS); mx = np.array([sr(np.roll(PS, int(j), 1)) for j in rng.integers(300, len(br) - 300, 600)]); a, b = pd.DataFrame(RA), pd.DataFrame(RB); a['勝平移'] = [(mx[:, i] < real[i]).mean() * 100 for i in range(6)]
        print(a.round(2).to_string(index=False)); print(f'6 組最大淨夏普 {np.nanmax(real):.2f}，平移後最大值 中位 {np.median(mx.max(1)):.2f}、95% {np.quantile(mx.max(1), .95):.2f}，p {(mx.max(1) >= np.nanmax(real)).mean():.2f}')
        c0 = dict(回撤=mdd(bx / 1.2), 夏普=sh(bx), 年化=ann(bx / 1.2), 去疫情回撤=mdd(bx[~cri] / 1.2), 去疫情夏普=sh(bx[~cri])); print('放現金：', {k: round(v, 2) for k, v in c0.items()}, '；全放主策略 回撤', round(mdd(bx), 1), '年化', round(ann(bx), 1), '；平常年', nor, '各年回撤', {k: round(v, 1) for k, v in ddy.items()}); print(b.round(2).to_string(index=False)); ST[w] = (a, b, c0, np.quantile(mx.max(1), .95), dict(zip(range(6), real)))
        w4 = bw.nsmallest(5); print('X1＋SP 最慘 5 週', {k[:10]: round(v * 100, 1) for k, v in w4.items()}, '→ 各規則 A／B（1 倍）', {nm(N, m): [(round(W(KEEP[w, N, m][1].sum(0))[k] * 100, 1), round(W(KEEP[w, N, m][1][1])[k] * 100, 1)) for k in w4.index] for N, m in RU})
    a, b, c0, luck95, re_ = ST['all']; a2, b2, c2, *_ = ST['day']; print('\n==== 判定')
    for i, (N, m) in enumerate(RU):
        r, r2 = a.iloc[i], a2.iloc[i]; A_ok = [r.淨夏普 > 1.5, r.相關 < .4, r.最差週 > 0, r.前半 > 0 and r.後半 > 0, r.淨夏普 > luck95, r2.淨夏普 > 0]; s = b[(b.規則 == nm(N, m)) & (b.型 == 'B只做空')].iloc[0]; s2 = b2[(b2.規則 == nm(N, m)) & (b2.型 == 'B只做空')].iloc[0]; bA = b[(b.規則 == nm(N, m)) & (b.型 == 'A多空')].iloc[0]; B_ok = [s.回撤 - c0['回撤'] >= 3, s.夏普 >= c0['夏普'] - .05, s.去疫情回撤 - c0['去疫情回撤'] >= 2, not (s.平常年成本 < -3), s2.回撤 >= c2['回撤'], max(s.需本金, s2.需本金) <= 20]; print(nm(N, m), 'A', ''.join('✓' if x else '✗' for x in A_ok), '需本金', round(max(bA.需本金, 0), 1), '｜B', ''.join('✓' if x else '✗' for x in B_ok))
    pd.to_pickle(KEEP, LAB / 'cache/m15_trend.pkl'); Q = KEEP['all', 2, 0][0]; D = build('all'); r = Q.iloc[5]; print('\n抽查 2天-甲 第6筆', r.to_dict())
