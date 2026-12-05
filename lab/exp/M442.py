# M-442：時點不變的報酬相關同業群 vs 現況產業過濾（V4.1 事件，開盤口徑 20 日）。判準見 registry_M.md M-442。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base, sig_for

END = pd.Timestamp('2024-11-24'); H = 20; NPEER = 20


def prk_row(x, m):
    o = np.full(x.shape, np.nan); k = m & np.isfinite(x)
    if k.sum() > 1: o[k] = pd.Series(x[k]).rank(pct=True).to_numpy()
    return o


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    sg = sig_for(B, {'v_ind': False}); RK = np.asarray(sg['RKV'], np.float64)
    Tr = np.asarray(B.get('TLD'), np.float64); U = np.asarray(B.get('U'), bool)
    V = np.asarray(B.F['VALID'], bool); CA = np.where(V, np.asarray(B.get('CAff'), np.float64), np.nan)
    R = pd.DataFrame(CA).pct_change(fill_method=None).to_numpy(copy=True); R[~V] = np.nan
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    LU = np.asarray(B.get('LUL'), bool)
    ind = B.P['meta']['industry'].to_numpy(); kn = pd.notna(ind)
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    score = np.where(U, Tr, np.nan)
    months = set(pd.Series(np.arange(T), index=d).groupby(d.to_period('M')).min().tolist())
    t0 = int(d.searchsorted(pd.Timestamp('2005-01-01'))); tend = int(d.searchsorted(END, side='right')) - H - 1
    rows = []; pidx = None
    for t in range(t0, tend):
        if t in months or pidx is None:
            win = R[max(0, t - 250):t]; ok = U[t - 1] & (np.isfinite(win).sum(0) >= 200); idx = np.nonzero(ok)[0]
            W = win[:, idx]; mu = np.nanmean(W, 0); sd = np.nanstd(W, 0); Z = np.nan_to_num((W - mu) / np.where(sd > 0, sd, np.nan)); Cm = (Z.T @ Z) / len(Z); np.fill_diagonal(Cm, -np.inf)
            pidx = np.full((N, NPEER), -1); pidx[idx] = idx[np.argsort(-Cm, axis=1)[:, :NPEER]]
        ev = np.nonzero(np.isfinite(RK[t]))[0]
        if not len(ev): continue
        e0, e1 = t + 1, t + 1 + H
        r = OAf[e1] / OA[e0] - 1; uu = U[t] & np.isfinite(OA[e0]); ubm = np.nanmean(np.clip(r[uu], -0.5, 0.5))
        sc = score[t]
        G2 = np.full(N, np.nan); G2[kn] = pd.Series(sc[kn]).groupby(ind[kn]).transform('median').to_numpy()
        pG = prk_row(G2, U[t]); lab_ok = (pG >= 0.5) | np.isnan(G2)
        has = pidx[:, 0] >= 0; vals = np.where(has[:, None], sc[np.where(pidx >= 0, pidx, 0)], np.nan)
        cnt = np.isfinite(vals).sum(1)
        with np.errstate(all='ignore'): P = np.where(cnt >= 10, np.nanmedian(vals, axis=1), np.nan)
        pP = prk_row(P, U[t]); peer_ok = (pP >= 0.5) | np.isnan(P)
        for j in ev:
            if not np.isfinite(OA[e0, j]) or LU[e0, j]: continue
            rows.append((d[t], bool(odd[j]), r[j] - ubm, bool(lab_ok[j]), bool(peer_ok[j])))
    D = pd.DataFrame(rows, columns=['t', 'odd', 'ex', 'lab', 'peer']).dropna()
    sets = {'探索：奇數 2005–15': D[D.odd & (D.t <= '2015-12-31')], '確認：偶數 2005–2024-11': D[~D.odd], '全部 2016–2024-11': D[D.t >= '2016-01-01']}
    L = [f'# M-442：同業群 vs 現況產業過濾（V4.1 事件、不含產業過濾；開盤 → 20 日後開盤，超額相對 U 等權；{D.t.min():%Y-%m}～{D.t.max():%Y-%m}）\n',
         f'事件數 {len(D)}；同業通過率 {D.peer.mean():.0%}、現況產業通過率 {D.lab.mean():.0%}、兩者同判 {(D.peer == D.lab).mean():.0%}\n',
         '註：相關係數以「各股標準化後缺值補 0」計算（缺值少時近似逐對相關）。同業分數與現況產業分數都是「該股的群體 T_ld 中位數」在當日 U 內各股同一分數中的百分位（同 signals.py 做法）。\n']
    res = {}
    st = lambda s: f'{len(s)} | {s.ex.mean():+.2%} | {s.ex.median():+.2%} | {(s.ex <= -0.10).mean():.1%} | {(s.ex >= 0.15).mean():.1%}'
    for nm, S in sets.items():
        L += [f'\n## {nm}', '| 組 | 筆數 | 平均超額 | 中位數 | 左尾 ≤ −10% | 右尾 ≥ +15% |', '|---|---|---|---|---|---|']
        for lab, s in (('同業 通過', S[S.peer]), ('同業 不通過', S[~S.peer]), ('現況產業 通過', S[S.lab]), ('現況產業 不通過', S[~S.lab]),
                       ('兩者皆通過', S[S.peer & S.lab]), ('只同業通過', S[S.peer & ~S.lab]), ('只產業通過', S[~S.peer & S.lab]), ('兩者皆不通過', S[~S.peer & ~S.lab])):
            L.append(f'| {lab} | {st(s)} |')
        a, b = S[S.peer], S[~S.peer]; c, e = S[S.lab], S[~S.lab]
        dm = a.ex.mean() - b.ex.mean(); dl = (a.ex <= -0.10).mean() - (b.ex <= -0.10).mean(); dr = (a.ex >= 0.15).mean() - (b.ex >= 0.15).mean()
        res[nm] = (dm, dr >= dl)
        L.append(f'同業 通過 − 不通過：平均 {dm:+.2%}、左尾 {dl*100:+.1f}pt、右尾 {dr*100:+.1f}pt｜現況產業：平均 {c.ex.mean() - e.ex.mean():+.2%}、左尾 {((c.ex <= -0.10).mean() - (e.ex <= -0.10).mean())*100:+.1f}pt、右尾 {((c.ex >= 0.15).mean() - (e.ex >= 0.15).mean())*100:+.1f}pt')
    k1, k2 = '探索：奇數 2005–15', '確認：偶數 2005–2024-11'
    ok = all(res[k][0] >= 0.01 and res[k][1] for k in (k1, k2))
    L.append(f"\n**判準：{'通過（可登記 L-193）' if ok else '不通過'}**（探索 {res[k1][0]:+.2%}、確認 {res[k2][0]:+.2%}）")
    return dict(summary='\n'.join(L) + '\n', headline=f"同業群{'通過' if ok else '不通過'}（{res[k1][0]:+.2%}／{res[k2][0]:+.2%}）", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
