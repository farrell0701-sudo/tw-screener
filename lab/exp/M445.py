# M-445：趨勢股（Supertrend 多方 ≥ 10 日）中 TRIX／TEMA 轉折的判斷力。判準見 registry_M.md M-445。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base

END = pd.Timestamp('2024-11-24'); HS = (5, 10, 20)


def ema(X, n): return pd.DataFrame(X).ewm(span=n, adjust=False).mean().to_numpy()


def supertrend(H, L, C, n=10, m=3.0):
    T, N = C.shape; pc = np.vstack([C[:1], C[:-1]])
    tr = np.nanmax(np.stack([H - L, np.abs(H - pc), np.abs(L - pc)]), axis=0)
    atr = pd.DataFrame(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    hl2 = (H + L) / 2; ub0 = hl2 + m * atr; lb0 = hl2 - m * atr
    ub = ub0.copy(); lb = lb0.copy(); up = np.ones((T, N), bool)
    for t in range(1, T):
        lb[t] = np.where((lb0[t] > lb[t - 1]) | (C[t - 1] < lb[t - 1]), lb0[t], lb[t - 1])
        ub[t] = np.where((ub0[t] < ub[t - 1]) | (C[t - 1] > ub[t - 1]), ub0[t], ub[t - 1])
        up[t] = np.where(up[t - 1], ~(C[t] < lb[t]), C[t] > ub[t])
        bad = ~np.isfinite(C[t]); up[t][bad] = up[t - 1][bad]
    return up


def turns(X):
    d1 = X[1:] - X[:-1]; s = np.full(X.shape, 0)
    sell = np.zeros(X.shape, bool); buy = np.zeros(X.shape, bool); rise = np.zeros(X.shape, bool); fall = np.zeros(X.shape, bool)
    sell[2:] = (d1[1:] < 0) & (d1[:-1] > 0); buy[2:] = (d1[1:] > 0) & (d1[:-1] < 0)
    rise[2:] = (d1[1:] > 0) & (d1[:-1] > 0); fall[2:] = (d1[1:] < 0) & (d1[:-1] < 0)
    return sell, buy, rise, fall


def main():
    B = Base(); d0 = pd.DatetimeIndex(B.dates); ts = int(d0.searchsorted(pd.Timestamp('2004-01-01'))); d = d0[ts:]; T, N = len(d), B.N
    cut = lambda a, dt=np.float64: np.asarray(a)[ts:].astype(dt)
    V = cut(B.F['VALID'], bool); CA = cut(B.F['CA']); Cf = cut(B.get('CAff'))
    af = np.where(CA > 0, Cf / CA, np.nan)
    C = pd.DataFrame(np.where(V, Cf, np.nan)).ffill().to_numpy()
    H = pd.DataFrame(np.where(V, cut(B.F['HA']) * af, np.nan)).ffill().to_numpy()
    L_ = pd.DataFrame(np.where(V, cut(B.F['LA']) * af, np.nan)).ffill().to_numpy()
    up = supertrend(H, L_, C)
    run = np.zeros((T, N), np.int16)
    for t in range(1, T): run[t] = np.where(up[t], run[t - 1] + 1, 0)
    E1 = ema(np.log(C), 12); E2 = ema(E1, 12); E3 = ema(E2, 12)
    TRIX = np.full((T, N), np.nan); TRIX[1:] = 1e4 * (E3[1:] - E3[:-1]); del E1, E2, E3
    F1 = ema(C, 12); F2 = ema(F1, 12); F3 = ema(F2, 12); TEMA = 3 * F1 - 3 * F2 + F3; del F1, F2, F3
    U = cut(B.get('U'), bool); pool = cut(B.get('pool'), bool)
    OA = cut(B.get('OA')); OA = np.where(V & (OA > 0), OA, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    LU = cut(B.get('LUL'), bool)
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    cond = U & V & up & (run >= 10)
    t0 = int(d.searchsorted(pd.Timestamp('2005-03-01'))); t1 = int(d.searchsorted(END, side='right')) - 21
    # 前視資訊（只用於結果）：20 日內最高收盤、20 日內是否跌破 Supertrend
    Cv = np.where(V, Cf, np.nan)
    fmax = pd.DataFrame(Cv[::-1]).rolling(20, min_periods=1).max().to_numpy()[::-1]; fmax = np.vstack([fmax[1:], np.full((1, N), np.nan)])
    dn = (~up).astype(float); fdn = pd.DataFrame(dn[::-1]).rolling(20, min_periods=1).max().to_numpy()[::-1]; fdn = np.vstack([fdn[1:], np.zeros((1, N))]) > 0
    ex = {}
    for h in HS:
        r = OAf[np.minimum(np.arange(T) + 1 + h, T - 1)] / OA[np.minimum(np.arange(T) + 1, T - 1)] - 1
        r = np.clip(r, -0.5, 0.5); bm = np.nanmean(np.where(U & np.isfinite(r), r, np.nan), axis=1)
        ex[h] = (r - bm[:, None]).astype(np.float32); del r
    buyok = ~np.vstack([LU[1:], np.zeros((1, N), bool)])
    del OA, OAf, H, L_, CA, af
    tmask = np.zeros(T, bool); tmask[t0:t1] = True
    tt = d.to_numpy()
    sets = {'探索：奇數 2005–15': (tmask & (tt <= np.datetime64('2015-12-31')))[:, None] & odd[None, :],
            '確認：偶數 2005–2024-11': tmask[:, None] & ~odd[None, :],
            '全部 2016–2024-11': (tmask & (tt >= np.datetime64('2016-01-01')))[:, None] & np.ones((1, N), bool),
            '趨勢股子集（T_ld 池）全部 2005–2024-11': tmask[:, None] & pool}

    def stat(mk):
        e5, e10, e20 = ex[5][mk], ex[10][mk], ex[20][mk]; k = np.isfinite(e20)
        return dict(n=int(k.sum()), e5=np.nanmean(e5), e10=np.nanmean(e10), e20=np.nanmean(e20), med=np.nanmedian(e20),
                    lt=np.mean(e20[k] <= -0.1), rt=np.mean(e20[k] >= 0.15), top=np.mean(top[mk][k]), brk=np.mean(fdn[mk][k]))
    top = fmax < Cv
    L = ['# M-445：趨勢股（Supertrend(10,3) 多方 ≥ 10 日）中 TRIX／TEMA 12 轉折（開盤口徑，超額相對 U 等權）\n']
    res = {}
    for ind, X in (('TRIX', TRIX), ('TEMA', TEMA)):
        sell, buy, rise, fall = turns(X); groups = {'賣點': sell, '續升日': rise, '買點': buy & buyok, '續降日': fall, '基準（全部）': np.ones((T, N), bool)}
        L.append(f'\n# {ind} 12')
        for sn, sm in sets.items():
            R = {g: stat(cond & sm & M) for g, M in groups.items()}
            L += [f'\n## {sn}', '| 組 | 筆數 | 5 日 | 10 日 | 20 日 | 20 日中位數 | 20 日左尾 ≤ −10% | 20 日右尾 ≥ +15% | 賣在高點率 | 20 日內跌破 ST |', '|---|---|---|---|---|---|---|---|---|---|']
            for g, r in R.items():
                L.append(f"| {g} | {r['n']} | {r['e5']:+.2%} | {r['e10']:+.2%} | {r['e20']:+.2%} | {r['med']:+.2%} | {r['lt']:.1%} | {r['rt']:.1%} | {r['top']:.1%} | {r['brk']:.1%} |")
            b0 = R['基準（全部）']; res[(ind, sn)] = (R['賣點']['e20'] - b0['e20'], (R['賣點']['top'] - b0['top']) * 100, R['買點']['e20'] - b0['e20'])
            a = res[(ind, sn)]; L.append(f'賣點 − 基準：20 日 {a[0]:+.2%}、賣在高點率 {a[1]:+.1f}pt｜買點 − 基準：20 日 {a[2]:+.2%}')
        del sell, buy, rise, fall, groups
    k1, k2 = ('TRIX', '探索：奇數 2005–15'), ('TRIX', '確認：偶數 2005–2024-11')
    sok = all(res[k][0] <= -0.01 and res[k][1] >= 5 for k in (k1, k2)); bok = all(res[k][2] >= 0.01 for k in (k1, k2))
    # 雙巴程度：每段多方趨勢（ST 多方且 run ≥ 10 起算到轉空）中的 TRIX 賣點次數
    sell, _, _, _ = turns(TRIX); seg_id = np.cumsum(np.vstack([np.ones((1, N), bool), ~up[1:] | ~up[:-1]]), axis=0)
    m = cond & sell; m[:t0] = False; m[t1:] = False; ti, jj = np.nonzero(m)
    cnt = pd.Series(1, index=pd.MultiIndex.from_arrays([jj, seg_id[ti, jj]])).groupby(level=[0, 1]).sum()
    L.append(f'\n雙巴程度（TRIX）：有賣點的多方趨勢段平均 {cnt.mean():.2f} 次賣點，中位數 {cnt.median():.0f}，≥ 3 次的比例 {(cnt >= 3).mean():.0%}')
    L.append(f"\n**判準（TRIX）：賣點 {'提名' if sok else '不提名'}；買點 {'提名' if bok else '不提名'}**")
    return dict(summary='\n'.join(L) + '\n', headline=f"TRIX 轉折：賣點{'提名' if sok else '不提名'}、買點{'提名' if bok else '不提名'}", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
