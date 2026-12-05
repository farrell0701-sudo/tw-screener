# M-448：TRIX 出場方式比較（A 第一次轉下／B 跌破訊號線／C 跌破 0／D 週線轉下）。判準見 registry_M.md M-448。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
from M445 import ema, supertrend, turns
from L155 import bull_line

END = pd.Timestamp('2024-11-24'); BUYC = (1 + 0.0015) / (1 - 0.00085); SELLC = (1 - 0.0015) * (1 - 0.00085 - 0.003)


def main():
    B = Base(); d0 = pd.DatetimeIndex(B.dates); ts = int(d0.searchsorted(pd.Timestamp('2004-01-01'))); d = d0[ts:]; T, N = len(d), B.N
    cut = lambda a, dt=np.float64: np.asarray(a)[ts:].astype(dt)
    V = cut(B.F['VALID'], bool); CA = cut(B.F['CA']); Cf = cut(B.get('CAff')); af = np.where(CA > 0, Cf / CA, np.nan)
    C = pd.DataFrame(np.where(V, Cf, np.nan)).ffill().to_numpy()
    H = pd.DataFrame(np.where(V, cut(B.F['HA']) * af, np.nan)).ffill().to_numpy()
    L_ = pd.DataFrame(np.where(V, cut(B.F['LA']) * af, np.nan)).ffill().to_numpy()
    up = supertrend(H, L_, C); del H, L_, CA, af
    run = np.zeros((T, N), np.int16)
    for t in range(1, T): run[t] = np.where(up[t], run[t - 1] + 1, 0)
    E1 = ema(np.log(C), 12); E2 = ema(E1, 12); E3 = ema(E2, 12); del E1, E2
    TRIX = np.full((T, N), np.nan); TRIX[1:] = 1e4 * (E3[1:] - E3[:-1]); del E3
    sell, buy, _, _ = turns(TRIX)
    sig = ema(np.nan_to_num(TRIX), 9)
    exB = np.zeros((T, N), bool); exB[1:] = (TRIX[1:] < sig[1:]) & (TRIX[:-1] >= sig[:-1])
    exC = np.zeros((T, N), bool); exC[1:] = (TRIX[1:] < 0) & (TRIX[:-1] >= 0)
    wk = pd.Series(np.arange(T), index=d).groupby(d.to_period('W-FRI')).max().to_numpy()
    lw = np.log(C[wk]); W1 = ema(lw, 12); W2 = ema(W1, 12); W3 = ema(W2, 12); TW = np.full(W3.shape, np.nan); TW[1:] = 1e4 * (W3[1:] - W3[:-1])
    ws, _, _, _ = turns(TW); exD = np.zeros((T, N), bool); exD[wk] = ws
    EXITS = {'A 第一次轉下': sell, 'B 跌破訊號線': exB, 'C 跌破 0': exC, 'D 週線轉下': exD}
    del TRIX, sig, W1, W2, W3, TW
    U = cut(B.get('U'), bool); LU = cut(B.get('LUL'), bool)
    OA = cut(B.get('OA')); OA = np.where(V & (OA > 0), OA * np.where(np.isfinite(Cf / C), 1, 1), np.nan)
    # 開盤價還原：OA（未還原）× 還原因子
    afo = np.where(cut(B.F['CA']) > 0, Cf / cut(B.F['CA']), np.nan); OA = OA * afo; OAf = pd.DataFrame(OA).ffill().to_numpy()
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    pool = cut(B.get('pool'), bool)
    ix = B.P['index']['TAIEX_P'].reindex(d).ffill().to_numpy(); bear = bull_line(ix, d)
    cond = U & V & up & (run >= 10) & pool & ~bear[:, None]
    buyok = np.zeros((T, N), bool); buyok[:-1] = np.isfinite(OA[1:]) & ~LU[1:]
    tE = int(d.searchsorted(END, side='right')) - 1; t0 = int(d.searchsorted(pd.Timestamp('2005-03-01')))
    ubm = lambda a, b: np.nanmean(np.clip(np.where(U[a - 1] & np.isfinite(OA[a]), OAf[b] / OA[a] - 1, np.nan), -0.9, 5))
    ALL = {}
    for vn, EX in EXITS.items():
        trades = []
        for j in range(N):
            bi = np.nonzero(cond[:, j] & buy[:, j] & buyok[:, j])[0]; si = np.nonzero(EX[:, j])[0]; nxt = -1
            for t in bi:
                if t < t0 or t <= nxt: continue
                k = np.searchsorted(si, t, side='right'); s_ = si[k] if k < len(si) else T
                s_ = min(s_, t + 250); e0, e1 = t + 1, s_ + 1
                if e1 > tE: break
                g = OAf[e1, j] / OA[e0, j] - 1
                if not np.isfinite(g): nxt = s_; continue
                net = (1 + g) * SELLC / BUYC - 1; trades.append((d[t], bool(odd[j]), e1 - e0, g, net, net - ubm(e0, e1))); nxt = s_
        ALL[vn] = pd.DataFrame(trades, columns=['t', 'odd', 'hold', 'gross', 'net', 'ex'])
    rng = np.random.default_rng(448)
    ci, cj = np.nonzero(cond & buyok); keep = (ci >= t0); ci, cj = ci[keep], cj[keep]
    sets = {'探索：奇數 2005–15': lambda x: x[x.odd & (x.t <= '2015-12-31')], '確認：偶數 2005–2024-11': lambda x: x[~x.odd], '全部 2016–2024-11': lambda x: x[x.t >= '2016-01-01']}
    cmask = {'探索：奇數 2005–15': odd[cj] & (d[ci] <= '2015-12-31'), '確認：偶數 2005–2024-11': ~odd[cj], '全部 2016–2024-11': d[ci] >= '2016-01-01'}

    def summ(x):
        n = x.net; w, l = n[n > 0], n[n <= 0]; yrs = max((x.t.max() - x.t.min()).days / 365.25, 1)
        return dict(n=len(x), py=len(x) / yrs, hold=x.hold.mean(), mean=n.mean(), med=n.median(), win=(n > 0).mean(),
                    pf=w.sum() / -l.sum() if len(l) and l.sum() < 0 else np.nan, aw=w.mean(), al=l.mean(), lt=(n <= -0.1).mean(), rt=(n >= 0.15).mean(),
                    pday=n.sum() / x.hold.sum())
    L = ['# M-448：TRIX 出場方式比較（進場同 M-447：TRIX 買點、T_ld 池、多空點之上、Supertrend 多方 ≥ 10 日；開盤成交、扣約 0.77% 成本；持有上限 250 日）\n',
         '| 資料集 | 出場 | 筆數 | 每年筆數 | 平均持有日 | 每筆淨 | 中位數 | 勝率 | 獲利因子 | 平均賺／賠 | 左尾 ≤ −10% | 右尾 ≥ +15% | 每持有日淨 | 對照每筆 | 差 |', '|' + '---|' * 15]
    res = {}
    for vn, Tr in ALL.items():
        for sn, f in sets.items():
            X = f(Tr); m = cmask[sn]; ii = np.nonzero(m)[0]; pick = rng.choice(ii, size=len(X), replace=len(ii) < len(X))
            hh = rng.permutation(X.hold.to_numpy()); a_, b_ = ci[pick] + 1, np.minimum(ci[pick] + 1 + hh, T - 1)
            g = OAf[b_, cj[pick]] / OA[a_, cj[pick]] - 1; Ctl = pd.DataFrame({'t': d[ci[pick]], 'hold': hh, 'net': (1 + g) * SELLC / BUYC - 1}).dropna()
            sx = summ(X); dc = sx['mean'] - Ctl.net.mean(); res[(vn, sn)] = (dc, sx['hold'])
            L.append(f"| {sn} | {vn} | {sx['n']} | {sx['py']:.0f} | {sx['hold']:.1f} | {sx['mean']:+.2%} | {sx['med']:+.2%} | {sx['win']:.0%} | {sx['pf']:.2f} | {sx['aw']:+.1%}／{sx['al']:+.1%} | {sx['lt']:.1%} | {sx['rt']:.1%} | {sx['pday']*100:+.3f}% | {Ctl.net.mean():+.2%} | {dc:+.2%} |")
    k1, k2 = '探索：奇數 2005–15', '確認：偶數 2005–2024-11'
    passed = {vn: min(res[(vn, k1)][0], res[(vn, k2)][0]) for vn in ALL if all(res[(vn, k)][0] >= 0.01 and res[(vn, k)][1] >= 15 for k in (k1, k2))}
    if passed:
        best = max(passed.values()); pick_ = [vn for vn in ALL if vn in passed and passed[vn] >= best - 0.002][0]
        verdict = f'通過：{"、".join(passed)}；選 {pick_}'
    else: verdict = '全部不通過'
    L.append(f"\n**判準：{verdict}**")
    return dict(summary='\n'.join(L) + '\n', headline=f'TRIX 出場比較：{verdict}', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
