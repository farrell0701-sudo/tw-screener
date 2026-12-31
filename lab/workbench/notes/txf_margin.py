"""O-217：台指期帳戶的爆倉檢查（工具＋以 O-202／O-203 小時 K 60MA 規則示範；不是新策略、沒有新訊號；資料 2017-05～2020，皆已看過）
使用者 2026-12-31：避險帳戶本金 ≤ 主策略的 20%，期貨有槓桿，不得爆倉，要用實際變動損益算。
作法：每筆交易用 1 分鐘高低價算「途中最壞帳面損益」w 與「結束損益」r（相對名目金額、扣成本）；
  保證金率用現行微台：原始 35,050、維持 26,900 元，除以一口名目（指數×10）；歷史保證金較低，用現行較嚴。
  追繳＝權益 < 維持保證金；爆倉＝權益 < 原始保證金的 25%（風險指標 25% 強制平倉；台指期夜盤豁免、會拖到隔天日盤）。
兩種下單方式：甲 固定口數（名目固定＝主策略的 m 倍，虧了不縮）；乙 固定槓桿（每次進場名目＝帳戶權益的 k 倍）。
壓力：對部位不利的漲跌停連續 1、2 天；保證金調高 50%。"""
import io, contextlib, sys, numpy as np, pandas as pd
IDX = float(sys.argv[1]) if len(sys.argv) > 1 else 38870.; IM, MM = 35050 / (IDX * 10), 26900 / (IDX * 10)
def path(T, K, u, side, isroll):
    ts = u.ts.to_numpy(); H, L, C = ((u[k].to_numpy(float) * u.f.to_numpy(float)) for k in ('high', 'low', 'close')); e = np.searchsorted(ts, K.te.to_numpy()); R = []
    for a, b, sd, g in T:
        i, j = e[a], e[b]; p = C[i]; adv = (L[i + 1:j + 1].min() if sd > 0 else H[i + 1:j + 1].max()); cost = side[a] + side[b] + sum(2 * side[t] for t in range(a + 1, b + 1) if isroll[t]); R.append((sd, K.trade_date[a], K.trade_date[b], min(sd * (adv / p - 1), 0) - side[a], g - cost, b - a))
    return pd.DataFrame(R, columns=['sd', 'd0', 'd1', 'w', 'r', 'hold'])
def fixed(q, m, c):   # 甲：名目＝m（主策略本金＝1），帳戶本金 c；每個起點都試，回報最低權益與需要的本金
    cum = np.r_[0, np.cumsum(q.r)][:-1]; low = cum + q.w.to_numpy(); need = max((cum[s] - low[s:].min()) for s in range(len(q))); return need * m, need * m + m * MM * 1.05
def lev(q, k, im=IM, mm=MM):   # 乙：固定槓桿；回報最低權益比、最低風險指標、追繳與爆倉次數
    eq = np.cumprod(1 + k * q.r); lo = 1 + k * q.w; notional = k * (1 - q.sd * q.w); ri = lo / (notional * im); return eq.iloc[-1], (np.r_[1, eq] / np.maximum.accumulate(np.r_[1, eq]) - 1).min(), ri.min(), int((lo < notional * mm).sum()), int((ri < .25).sum())
def lowest(q, k):   # 乙：從任何一筆開始，途中（1 分鐘高低價）帳戶權益最低剩多少
    e = np.r_[1, np.cumprod(1 + k * q.r)]; lo = e[:-1] * (1 + k * q.w.to_numpy()); return min((lo[s:].min() / e[s]) for s in range(len(q)))
if __name__ == '__main__':
    s_ = open('txf_h60ma.py', encoding='utf-8').read()
    with contextlib.redirect_stdout(io.StringIO()): exec(s_.replace('Path(__file__)', "Path('txf_h60ma.py')"))
    Q = path(main[2], K, u, side, isroll); S = {'只做空': Q[Q.sd < 0].reset_index(drop=True), '多空都做': Q}
    print(f'指數 {IDX:,.0f}：微台一口名目 {IDX * 10:,.0f} 元；原始保證金率 {IM:.1%}（最高槓桿 {1 / IM:.1f} 倍）、維持 {MM:.1%}'); print('單筆：', {n: dict(筆=len(q), 途中最壞=round(q.w.min() * 100, 2), 結束最賠=round(q.r.min() * 100, 2), 最長連賠=max((lambda z: [len(list(g)) for k_, g in __import__('itertools').groupby(z) if k_])((q.r <= 0).tolist()))) for n, q in S.items()})
    print('\n甲 固定口數：從最壞的日子開始，帳戶要多少本金才不被追繳（占主策略本金 %）')
    rng = np.random.default_rng(217); yrs = len(D) / 246
    for n, q in S.items():
        for m in (.25, .5, 1.):
            dd, need = fixed(q, m, .2); r, w_ = q.r.to_numpy(), q.w.to_numpy(); N = len(q); n5 = int(N / yrs * 5); st = rng.integers(0, N - 10, (4000, n5 // 10 + 1)); ix = (st[:, :, None] + np.arange(10)).reshape(4000, -1)[:, :n5]; cum = np.cumsum(r[ix], 1); prev = np.c_[np.zeros(4000), cum[:, :-1]]; low = (prev + w_[ix]).min(1); ruin = {c: ((c + m * low) < m * MM * 1.05).mean() for c in (.1, .15, .2)}
            print(f'  {n} 名目 {m:.2f} 倍：樣本內最多賠 {dd:.1%}、需要本金 {need:.1%}；重抽 5 年被追繳機率 ' + '、'.join(f'本金{c:.0%} {v:.0%}' for c, v in ruin.items()))
    print('\n乙 固定槓桿（名目＝帳戶權益 k 倍，每次進場重算）')
    for n, q in S.items():
        for k in (1, 2, 2.5, 3, 5, 8, 10.9): f, dd, ri, mc, bu = lev(q, k); f2 = lev(q, k, IM * 1.5, MM * 1.5); print(f'  {n} {k:>4} 倍：期末權益 {f:.2f}、最低點剩 {lowest(q, k):.0%}、最低風險指標 {ri:.0%}、追繳 {mc} 次、爆倉 {bu} 次｜保證金調高 50% 時 追繳 {f2[3]}、爆倉 {f2[4]}')
    print('\n壓力：進場後立刻遇到不利漲跌停（每天 10%）'); 
    for k in (1, 2, 2.5, 3, 3.5, 4, 5, 8, 10.9):
        o = []
        for nm, x in (('空單漲停1天', .10), ('空單漲停2天', .21), ('多單跌停1天', -.10), ('多單跌停2天', -.19)): eq_ = 1 - k * abs(x); nt = k * (1 + x); o.append(f'{nm} 剩 {eq_:.0%} ' + ('爆倉' if eq_ < .25 * nt * IM else '追繳' if eq_ < nt * MM else '安全'))
        print(f'  {k:>4} 倍：' + '｜'.join(o))
    ks = [(k, 1 - k * .21 >= k * 1.21 * MM * 1.5, 1 - k * .21 >= k * 1.21 * MM) for k in np.arange(1, 8, .05)]; print('空單撐過 2 天漲停且不被追繳：槓桿上限', round(max(k for k, a, b in ks if b), 2), '；同時保證金調高 50%：', round(max(k for k, a, b in ks if a), 2))
    print('\n避險要贏過「放現金」：同樣總資金，主策略 100：避險帳戶 20'); 
    P = main[3]; rr = np.r_[0, c[1:] / c[:-1] - 1]; 
    sg = pd.Series(np.where(P < 0, P * rr, 0)).groupby(td).sum().reindex(D).fillna(0).to_numpy(); cost_s = np.zeros(len(D)); di = {d: i for i, d in enumerate(D)}
    for a, b, sd, g in main[2]:
        if sd < 0: cost_s[di[pd.Timestamp(K.trade_date[a])]] += side[a]; cost_s[di[pd.Timestamp(K.trade_date[b])]] += side[b] + sum(2 * side[t] for t in range(a + 1, b + 1) if isroll[t])
    so = sg - cost_s; F_ = lambda v: f'年化 {ann(v) * 100:.1f}%、回撤 {mdd(v) * 100:.1f}%、夏普 {sh(v):.2f}、Calmar {ann(v) / -mdd(v):.2f}'; nc = ~cri
    for nm, v in (('全放 X1＋SP', B), ('83% X1＋SP＋17% 現金', B / 1.2), ('83% X1＋SP＋17% 避險帳戶（只做空、名目 0.5 倍＝槓桿 2.5）', (B + .5 * so) / 1.2), ('同上，多空都做', (B + .5 * main[1]) / 1.2)): print(f'  {nm}：{F_(v)}｜去 2020-02～04：回撤 {mdd(v[nc]) * 100:.1f}%、夏普 {sh(v[nc]):.2f}')
    y = np.asarray(D.year); print('  只做空 名目 0.5 倍，各年損益（占主策略 %）', {int(a): round(float(so[y == a].sum() * 50), 1) for a in np.unique(y)})
