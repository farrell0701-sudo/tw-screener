# M-450：影片「趨勢交易全攻略」三個主張的台股驗證（A 密集突破、B 斜率加速、C 第一次回撤）。判準見 registry_M.md M-450。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base

END = pd.Timestamp('2024-11-24'); HS = (20, 60, 120)


def main():
    B = Base(); d0 = pd.DatetimeIndex(B.dates); ts = int(d0.searchsorted(pd.Timestamp('2003-06-01'))); d = d0[ts:]; T, N = len(d), B.N
    cut = lambda a, dt=np.float32: np.asarray(a)[ts:].astype(dt)
    V = cut(B.F['VALID'], bool); CA = cut(B.F['CA']); Cf = cut(B.get('CAff')); af = np.where(CA > 0, Cf / CA, np.nan).astype(np.float32)
    C = pd.DataFrame(np.where(V, Cf, np.nan)).ffill()
    LOW = pd.DataFrame(np.where(V, cut(B.F['LA']) * af, np.nan)).ffill().to_numpy(np.float32)
    ma = {n: C.rolling(n, min_periods=int(n * 0.8)).mean().to_numpy(np.float32) for n in (20, 60, 120)}
    em = {n: C.ewm(span=n, adjust=False).mean().to_numpy(np.float32) for n in (20, 60, 120)}
    Cn = C.to_numpy(np.float32); del C
    stack = np.stack([ma[20], ma[60], ma[120], em[20], em[60], em[120]])
    band = (np.nanmax(stack, 0) / np.nanmin(stack, 0) - 1).astype(np.float32); del stack
    bull = (ma[20] > ma[60]) & (ma[60] > ma[120]) & (em[20] > em[60]) & (em[60] > em[120])
    U = cut(B.get('U'), bool) & V; AMT = cut(B.F['AMT20'])
    OA = cut(B.get('OA')); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy(np.float32)
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    sh = lambda X, k, fill=np.nan: np.vstack([np.full((k,) + X.shape[1:], fill, X.dtype), X[:-k]])
    ex = {}
    for h in HS:
        a = np.minimum(np.arange(T) + 1, T - 1); b = np.minimum(np.arange(T) + 1 + h, T - 1)
        r = np.clip(OAf[b] / OA[a] - 1, -0.5, 0.5); bm = np.nanmean(np.where(U & np.isfinite(r), r, np.nan), axis=1); ex[h] = (r - bm[:, None]).astype(np.float32); del r
    t0 = int(d.searchsorted(pd.Timestamp('2005-01-01'))); t1 = int(d.searchsorted(END, side='right')) - 121
    tm = np.zeros(T, bool); tm[t0:t1] = True; tt = d.to_numpy()
    sets = {'探索：奇數 2005–15': (tm & (tt <= np.datetime64('2015-12-31')))[:, None] & odd[None, :], '確認：偶數 2005–2024-11': tm[:, None] & ~odd[None, :]}
    # A
    dense = band < 0.02; dense20 = pd.DataFrame(dense.astype(np.float32)).rolling(20, min_periods=1).max().to_numpy() > 0
    flat = np.abs(ma[120] / sh(ma[120], 120) - 1) < 0.10
    start = bull & ~sh(bull, 1, False)
    A_ev = U & start & dense20 & flat; A_ctl2 = U & start & ~dense20
    dcount = pd.DataFrame((band < 0.03).astype(np.float32)).rolling(250, min_periods=120).sum().to_numpy()
    # B
    dev = Cn / ma[60] - 1; vr = AMT / pd.DataFrame(AMT).shift(20).rolling(100, min_periods=60).mean().to_numpy(np.float32)
    B_ev = U & (dev >= 0.5) & (vr >= 2); B_ctl = U & (dev >= 0.2) & (dev < 0.5)
    # C
    run = np.zeros((T, N), np.int16)
    for t in range(1, T): run[t] = np.where(bull[t], run[t - 1] + 1, 0)
    r250 = Cn / sh(Cn, 250) - 1
    stable = U & (run >= 20) & (ma[60] > sh(ma[60], 20)) & (ma[120] > sh(ma[120], 20)) & (r250 >= 0.3) & (r250 <= 1.5)
    Cev = {}
    for n in (20, 60, 120):
        touch = (LOW <= ma[n]) & (run >= 1)
        seen = np.zeros((T, N), bool); first = np.zeros((T, N), bool); s_ = np.zeros(N, bool)
        for t in range(T):
            s_ = np.where(run[t] == 0, False, s_); first[t] = touch[t] & ~s_ & stable[t]; s_ = s_ | touch[t]
        Cev[n] = first
    base = U.copy()

    def st(mk):
        o = {h: np.nanmean(ex[h][mk]) for h in HS}; e = ex[60][mk]; e = e[np.isfinite(e)]
        return len(e), o, np.mean(e <= -0.2) if len(e) else np.nan, np.mean(e >= 0.3) if len(e) else np.nan
    L = ['# M-450：影片「趨勢交易全攻略」主張的台股驗證（開盤口徑、超額相對 U 等權；2005～2024-11-24）\n']
    verdict = {}
    groups = {'A 密集後多頭排列首日': (A_ev, 1), '　對照：多頭排列首日（無密集）': (A_ctl2, 0), 'B 斜率加速＋量增': (B_ev, -1), '　對照：乖離 20%～50%': (B_ctl, 0),
              'C 第一次回撤到 MA20': (Cev[20], 1), 'C 第一次回撤到 MA60': (Cev[60], 1), 'C 第一次回撤到 MA120': (Cev[120], 1), '　對照：穩定上升趨勢全部日': (stable, 0), '全部 U 日（對照①）': (base, 0)}
    res = {}
    for sn, sm in sets.items():
        L += [f'\n## {sn}', '| 組 | 筆數 | 20 日 | 60 日 | 120 日 | 60 日左尾 ≤ −20% | 60 日右尾 ≥ +30% |', '|---|---|---|---|---|---|---|']
        R = {g: st(M & sm) for g, (M, _) in groups.items()}
        for g, (n, o, lt, rt) in R.items(): L.append(f'| {g} | {n} | {o[20]:+.2%} | {o[60]:+.2%} | {o[120]:+.2%} | {lt:.1%} | {rt:.1%} |')
        b60 = R['全部 U 日（對照①）'][1][60]
        for g, (_, sgn) in groups.items():
            if sgn: res.setdefault(g, []).append((R[g][1][60] - b60, sgn))
        q = A_ev & sm; ti, jj = np.nonzero(q); dc = dcount[ti, jj]; e120 = ex[120][ti, jj]; k = np.isfinite(dc) & np.isfinite(e120)
        if k.sum() >= 30:
            g3 = pd.qcut(pd.Series(dc[k]).rank(method='first'), 3, labels=['短', '中', '長'])
            m = pd.Series(e120[k]).groupby(g3.values, observed=True).mean(); dm = pd.Series(dc[k]).groupby(g3.values, observed=True).mean()
            L.append('「橫有多長豎有多高」（A 事件依前 250 日密集天數三分位，120 日超額）：' + '、'.join(f'{x}（平均 {dm[x]:.0f} 日）{m[x]:+.2%}' for x in ['短', '中', '長']))
    L.append('\n## 判讀（60 日超額 − 全部 U 日）')
    for g, v in res.items():
        a, sgn = v[0][0], v[0][1]; b = v[1][0]
        sup = all(x * sgn >= 0.01 for x, _ in v); opp = all(x * sgn < 0 for x, _ in v)
        L.append(f"- {g}：探索 {a:+.2%}、確認 {b:+.2%} → **{'支持' if sup else '不支持（方向相反）' if opp else '證據不足'}**")
    return dict(summary='\n'.join(L) + '\n', headline='影片主張驗證（描述）', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
