# M-462：壓不住噴發（布林上軌壓縮後帶量突破）事件訊號層。判準見 registry_M.md M-462。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base

END = pd.Timestamp('2023-12-31'); BUYC = (1 + 0.0015) / (1 - 0.00085); SELLC = (1 - 0.0015) * (1 - 0.00085 - 0.003)


def build(B):
    d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    C = pd.DataFrame(np.where(V, Cf, np.nan)).ffill(); VOL = pd.DataFrame(np.where(V, np.load(LAB / 'cache' / 'panel' / 'V.npy', mmap_mode='r'), np.nan))
    ma5, ma20, ma60 = (C.rolling(n, min_periods=n).mean() for n in (5, 20, 60)); up = ma20 + 2 * C.rolling(20, min_periods=20).std()
    ret = C.pct_change(fill_method=None)
    near = ((ma5 / up - 1).abs() < 0.03) & ((C / up - 1).abs() < 0.04)
    squeeze = near.shift(1).rolling(10).sum() >= 7
    calm = ret.abs().shift(1).rolling(10).max() < 0.05
    creep = (C.shift(1) > C.shift(11)) & (ma20 > ma20.shift(5)) & (ma60 > ma60.shift(10)) & (C > ma60)
    fire = (ret > 0.04) & (VOL > VOL.rolling(20, min_periods=15).mean() * 2) & (C > up) & (VOL > 500000)
    U = np.asarray(B.get('U'), bool) & V
    ev = (squeeze & calm & creep & fire).to_numpy() & U
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    return dict(d=d, T=T, N=N, C=C.to_numpy(), ma60=ma60.to_numpy(), ret=ret.to_numpy(), ev=ev, creep=creep.to_numpy() & U, U=U, OA=OA, OAf=OAf,
                LU=np.asarray(B.get('LUL'), bool), odd=(pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy())


def exit_day(D, t, j, tE):
    """t 日訊號、t+1 開盤買；回傳出場訊號日 s（s+1 開盤賣）。"""
    C, ma60, OA = D['C'], D['ma60'], D['OA']; e0 = t + 1; px = OA[e0, j]; hi = -np.inf
    for s in range(e0, min(tE, D['T'] - 2)):
        c = C[s, j]
        if not np.isfinite(c): continue
        hi = max(hi, c)
        if c <= px * 0.9 or c < ma60[s, j] or (hi >= px * 1.15 and c <= hi * 0.9): return s
    return None


def main():
    B = Base(); D = build(B); d, T = D['d'], D['T']; OA, OAf, U, LU, odd = D['OA'], D['OAf'], D['U'], D['LU'], D['odd']
    t0 = int(d.searchsorted(pd.Timestamp('2005-01-01'))); tE = int(d.searchsorted(END, side='right')) - 1
    ex = {}
    for h in (20, 60):
        a = np.minimum(np.arange(T) + 1, T - 1); b = np.minimum(np.arange(T) + 1 + h, T - 1)
        r = np.clip(OAf[b] / OA[a] - 1, -0.5, 0.5); bm = np.nanmean(np.where(U & np.isfinite(r), r, np.nan), axis=1); ex[h] = r - bm[:, None]
    gap = np.full((T, D['N']), np.nan); gap[:-1] = OA[1:] / D['C'][:-1] - 1
    rows = []
    for t, j in zip(*np.nonzero(D['ev'])):
        if t < t0 or t + 61 > tE or not np.isfinite(OA[t + 1, j]) or LU[t + 1, j]: continue
        s = exit_day(D, t, j, tE); net = np.nan; hold = np.nan
        if s is not None: g = OAf[s + 1, j] / OA[t + 1, j] - 1; net = (1 + g) * SELLC / BUYC - 1; hold = s + 1 - (t + 1)
        rows.append((d[t], bool(odd[j]), ex[20][t, j], ex[60][t, j], gap[t, j], net, hold))
    E_ = pd.DataFrame(rows, columns=['t', 'odd', 'e20', 'e60', 'gap', 'net', 'hold'])
    rng = np.random.default_rng(462); ci, cj = np.nonzero(D['creep'][:tE - 61]); keep = ci >= t0; ci, cj = ci[keep], cj[keep]
    sets = {'探索：奇數 2005–15': (E_.odd & (E_.t <= '2015-12-31'), odd[cj] & (d[ci] <= '2015-12-31')), '確認：偶數 2005–2023': (~E_.odd, ~odd[cj]),
            '全部 2016–2023': (E_.t >= '2016-01-01', d[ci] >= '2016-01-01')}
    L = ['# M-462：壓不住噴發事件（開盤口徑；研究至 2023-12-31）\n', f'事件總數 {len(E_)}（約每年 {len(E_) / 19:.0f} 筆）；隔日開盤跳空平均 {E_.gap.mean():+.2%}、中位數 {E_.gap.median():+.2%}\n',
         '| 資料集 | 筆數 | 20 日超額 | 60 日超額 | 60 日中位數 | 60 日左尾 ≤ −20% | 60 日右尾 ≥ +30% | 照原策略出場 每筆淨 | 勝率 | 平均持有日 | 隨機對照每筆 | 差 |', '|' + '---|' * 12]
    res = {}
    for sn, (m, cm) in sets.items():
        S = E_[m]; tr = S.dropna(subset=['net']); ii = np.nonzero(cm)[0]
        pick = rng.choice(ii, size=max(len(tr), 1), replace=len(ii) < len(tr)); hh = rng.permutation(tr.hold.to_numpy().astype(int)) if len(tr) else np.array([20])
        a, b = ci[pick] + 1, np.minimum(ci[pick] + 1 + hh, T - 1); g = OAf[b, cj[pick]] / OA[a, cj[pick]] - 1; ctl = np.nanmean((1 + g) * SELLC / BUYC - 1)
        res[sn] = (S.e60.mean(), tr.net.mean() - ctl)
        L.append(f'| {sn} | {len(S)} | {S.e20.mean():+.2%} | {S.e60.mean():+.2%} | {S.e60.median():+.2%} | {(S.e60 <= -0.2).mean():.1%} | {(S.e60 >= 0.3).mean():.1%} | {tr.net.mean():+.2%} | {(tr.net > 0).mean():.0%} | {tr.hold.mean():.1f} | {ctl:+.2%} | {tr.net.mean() - ctl:+.2%} |')
    k = ('探索：奇數 2005–15', '確認：偶數 2005–2023'); ok = all(res[x][0] >= 0.015 and res[x][1] >= 0.01 for x in k)
    yr = E_.groupby(E_.t.dt.year).agg(n=('e60', 'size'), e60=('e60', 'mean'))
    L.append('\n逐年事件數／60 日超額：' + '、'.join(f'{y} {int(r.n)}／{r.e60:+.1%}' for y, r in yr.iterrows()))
    L.append(f"\n**判準：{'通過（登記 L-197）' if ok else '不通過'}**")
    return dict(summary='\n'.join(L) + '\n', headline=f"壓不住噴發：{'通過' if ok else '不通過'}", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
