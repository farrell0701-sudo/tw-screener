# L-193：TRIX 跌破 0 出場的組合層回測（E1／E2 進場 × C／ATR 出場）。判準見 registry_L.md L-193。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from M445 import ema, supertrend, turns
from L155 import bull_line

END = pd.Timestamp('2024-11-24'); FEE, TAX, SLIP = 0.00085, 0.003, 0.0015; NS = 10; SEEDS = (1000, 2000, 3000); NP = 100
SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24-11': ('2021-01-01', '2024-11-24')}


def build(B):
    d0 = pd.DatetimeIndex(B.dates); ts = int(d0.searchsorted(pd.Timestamp('2004-01-01'))); te = int(d0.searchsorted(END, side='right'))
    d = d0[ts:te]; T, N = len(d), B.N; cut = lambda a, dt=np.float64: np.asarray(a)[ts:te].astype(dt)
    V = cut(B.F['VALID'], bool); CA = cut(B.F['CA']); Cf = cut(B.get('CAff')); af = np.where(CA > 0, Cf / CA, np.nan)
    C = pd.DataFrame(np.where(V, Cf, np.nan)).ffill().to_numpy()
    H = pd.DataFrame(np.where(V, cut(B.F['HA']) * af, np.nan)).ffill().to_numpy(); Lw = pd.DataFrame(np.where(V, cut(B.F['LA']) * af, np.nan)).ffill().to_numpy()
    up = supertrend(H, Lw, C); del H, Lw
    run = np.zeros((T, N), np.int16)
    for t in range(1, T): run[t] = np.where(up[t], run[t - 1] + 1, 0)
    E1 = ema(np.log(C), 12); E2 = ema(E1, 12); E3 = ema(E2, 12); del E1, E2
    TRIX = np.full((T, N), np.nan); TRIX[1:] = 1e4 * (E3[1:] - E3[:-1]); del E3
    _, buy, _, _ = turns(TRIX); exC = np.zeros((T, N), bool); exC[1:] = (TRIX[1:] < 0) & (TRIX[:-1] >= 0); del TRIX
    U = cut(B.get('U'), bool); pool = cut(B.get('pool'), bool); LU = cut(B.get('LUL'), bool)
    R4 = cut(B.get('R4M')); DH = cut(B.get('DHC250')); TLD = cut(B.get('TLD')); ATRP = cut(B.F['ATR']) / np.where(CA > 0, CA, np.nan)
    ix = B.P['index']['TAIEX_P'].reindex(d).ffill().to_numpy(); bear = bull_line(ix, d)
    OA = cut(B.get('OA')); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    rp = np.full((T, N), np.nan)
    for t in range(T):
        m = U[t] & np.isfinite(R4[t])
        if m.sum() > 50: rp[t, m] = pd.Series(R4[t, m]).rank(pct=True).to_numpy()
    st2 = U & V & (rp >= 0.9) & (DH >= -0.05) & pool & ~bear[:, None]
    ev = {'E1': U & V & up & (run >= 10) & pool & ~bear[:, None] & buy, 'E2': np.zeros((T, N), bool)}
    ev['E2'][1:] = st2[1:] & ~st2[:-1]
    score = {'E1': TLD, 'E2': R4}
    return dict(d=d, T=T, N=N, C=pd.DataFrame(np.where(V, Cf, np.nan)).ffill().to_numpy(), OA=OA, OAf=OAf, LU=LU, ATRP=ATRP, exC=exC, ev=ev, score=score)


def exits(D, kind):
    """每個 (t, j) 事件的出場訊號日 s（快取）。"""
    T, C, OA = D['T'], D['C'], D['OA']; cache = {}
    exC = D['exC']; ATRP = D['ATRP']; idx = {j: np.nonzero(exC[:, j])[0] for j in range(D['N'])} if kind == 'C' else None

    def f(t, j):
        if (t, j) in cache: return cache[(t, j)]
        e0 = t + 1
        if kind == 'C':
            si = idx[j]; k = np.searchsorted(si, t, side='right'); s = si[k] if k < len(si) else T
        else:
            dd = np.clip(4 * ATRP[t, j], 0.04, 0.15) if np.isfinite(ATRP[t, j]) else 0.10
            seg = C[e0:min(T, e0 + 251), j]; hi = np.maximum.accumulate(seg); hit = np.nonzero(seg < hi * (1 - dd))[0]; s = e0 + hit[0] if len(hit) else T
        s = min(s, t + 250, T - 2); cache[(t, j)] = s; return s
    return f


def path(D, ent, xf, p, sb):
    T, d, C, OA, OAf, LU = D['T'], D['d'], D['C'], D['OA'], D['OAf'], D['LU']; ev, sc = D['ev'][ent], D['score'][ent]
    rng = np.random.default_rng(sb + p); s0 = int(d.searchsorted(pd.Timestamp('2005-01-01'))) + p % 20
    cash = 1.0; pos = {}; eq = np.full(T, np.nan); eqp = 1.0; cnt = np.zeros(T)
    evd = [np.nonzero(ev[t])[0] for t in range(T)]
    for i in range(s0, T):
        for j in [j for j, q in pos.items() if q['s'] + 1 == i]:
            q = pos.pop(j); cash += q['sh'] * OAf[i, j] * (1 - SLIP) * (1 - FEE - TAX)
        t = i - 1; c = evd[t]
        if len(pos) < NS and len(c):
            c = c[rng.random(len(c)) >= 0.2]; c = c[np.argsort(-np.nan_to_num(sc[t, c], nan=-1e9), kind='stable')]
            for j in c:
                if len(pos) >= NS: break
                if j in pos or not np.isfinite(OA[i, j]) or LU[i, j]: continue
                amt = min(eqp / NS, cash)
                if amt <= 0: break
                cash -= amt; pos[j] = dict(sh=amt * (1 - FEE) / (OA[i, j] * (1 + SLIP)), s=xf(t, j))
        v = cash + sum(q['sh'] * C[i, j] for j, q in pos.items()); eq[i] = v; eqp = v; cnt[i] = len(pos)
    r = pd.Series(eq, index=d).dropna().pct_change().fillna(0)
    return r, pd.Series(cnt, index=d).iloc[s0:]


def main():
    B = Base(); D = build(B); dd = pd.DatetimeIndex(B.dates); trp = pd.Series(B.get('TAIEX_TR_RET'), index=dd)
    XF = {'C': exits(D, 'C'), 'ATR': exits(D, 'ATR')}; R = {}; CNT = {}
    for ent in ('E1', 'E2'):
        for ex in ('C', 'ATR'):
            out = [path(D, ent, XF[ex], p, sb) for sb in SEEDS for p in range(NP)]; R[f'{ent}-{ex}'] = [o[0] for o in out]; CNT[f'{ent}-{ex}'] = pd.concat([o[1] for o in out], axis=1).mean(axis=1)
    xs = full.FullSim(engine.load_spec('x_dh5'), B); X = E.path_mean([xs.path(p, 1000, end=str(END.date()))[0] for p in range(100)])

    def seg(P, lo, hi):
        M = np.array([E.met(p.loc[lo:hi]) for p in P]); return np.nanmedian(M, axis=0)
    L = ['# L-193：TRIX 跌破 0 出場組合層（10 檔、3 種子 × 100 路徑中位數；至 2024-11-24）\n', '| 版本 | ' + ' | '.join(SG) + ' | 平均持股數 |', '|' + '---|' * (len(SG) + 2)]
    T_ = {k: {s: seg(v, lo, hi) for s, (lo, hi) in SG.items()} for k, v in R.items()}
    for k in R: L.append(f'| {k} | ' + ' | '.join(f'{T_[k][s][0]:+.1%}／{T_[k][s][1]:.1%}／{T_[k][s][2]:.2f}' for s in SG) + f' | {CNT[k].mean():.1f} |')
    L.append('| 加權報酬指數 | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*E.met(trp.loc[lo:hi])[:3]) for lo, hi in SG.values()) + ' | — |')
    L.append('| x_dh5（種子 1000 平均，參考） | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*E.met(X.loc[lo:hi])[:3]) for lo, hi in SG.values()) + ' | — |')
    L.append('\n格式：年化／最大回撤／Calmar。\n')
    L += ['| 進場 | ΔCalmar C − ATR 2005–15 | 2016–20 | 2021–24-11 | P（2016–24-11） | 種子方向 | 判定 |', '|---|---|---|---|---|---|---|']; verdict = {}
    for ent in ('E1', 'E2'):
        a, b = R[f'{ent}-C'], R[f'{ent}-ATR']; dc = {s: T_[f'{ent}-C'][s][2] - T_[f'{ent}-ATR'][s][2] for s in SG}
        pv = E.boot_p(E.path_mean(a), E.path_mean(b), lo='2016-01-01', hi='2024-11-24'); sd = []
        for k in range(3):
            sl = slice(k * NP, (k + 1) * NP)
            sd.append(''.join('+' if seg(a[sl], *SG[s])[2] > seg(b[sl], *SG[s])[2] else '−' for s in ('2016–20', '2021–24-11')))
        ok = dc['2016–20'] >= 0.15 and dc['2021–24-11'] >= 0.15 and pv >= 0.8 and len(set(sd)) == 1; verdict[ent] = ok
        L.append(f"| {ent} | {dc['2005–15']:+.2f} | {dc['2016–20']:+.2f} | {dc['2021–24-11']:+.2f} | {pv:.2f} | {' '.join(sd)} | {'C 較佳' if ok else '無差別或較差'} |")
    L += ['\n| 與 x_dh5 日報酬相關 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    for k in ('E1-C', 'E2-C'):
        m = E.path_mean(R[k]); L.append(f'| {k} | ' + ' | '.join(f'{m.loc[lo:hi].corr(X.reindex(m.index).loc[lo:hi]):.2f}' for lo, hi in SG.values()) + ' |')
    var = 0.26 ** 2 / 252; nglob = 817 + 4
    for k in ('E1-C', 'E2-C'):
        m = E.path_mean(R[k]).loc['2005':]; L.append(f'\nDSR {k}：本線 N=4 {E.dsr(m, 4, var):.3f}｜血緣 N=4 {E.dsr(m, 4, var):.3f}｜全域 N={nglob} {E.dsr(m, nglob, var):.3f}')
    head = '；'.join(f"{e}：{'C 較佳' if v else 'C 與 ATR 無差別或較差'}" for e, v in verdict.items())
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=4)


if __name__ == '__main__':
    print(main()['summary'])
