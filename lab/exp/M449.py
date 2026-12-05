# M-449：已驗證因子進場，比較 TRIX 跌破 0、ATR 移動停損、固定 20 日、打亂對照。判準見 registry_M.md M-449。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
from M445 import ema
from L155 import bull_line

END = pd.Timestamp('2024-11-24'); BUYC = (1 + 0.0015) / (1 - 0.00085); SELLC = (1 - 0.0015) * (1 - 0.00085 - 0.003)


def main():
    B = Base(); d0 = pd.DatetimeIndex(B.dates); ts = int(d0.searchsorted(pd.Timestamp('2004-01-01'))); d = d0[ts:]; T, N = len(d), B.N
    cut = lambda a, dt=np.float64: np.asarray(a)[ts:].astype(dt)
    V = cut(B.F['VALID'], bool); CA = cut(B.F['CA']); Cf = cut(B.get('CAff')); af = np.where(CA > 0, Cf / CA, np.nan)
    C = pd.DataFrame(np.where(V, Cf, np.nan)).ffill().to_numpy()
    E1 = ema(np.log(C), 12); E2 = ema(E1, 12); E3 = ema(E2, 12); del E1, E2
    TRIX = np.full((T, N), np.nan); TRIX[1:] = 1e4 * (E3[1:] - E3[:-1]); del E3
    exC = np.zeros((T, N), bool); exC[1:] = (TRIX[1:] < 0) & (TRIX[:-1] >= 0); del TRIX
    ATRP = cut(B.F['ATR']) / np.where(CA > 0, CA, np.nan)
    U = cut(B.get('U'), bool); pool = cut(B.get('pool'), bool); LU = cut(B.get('LUL'), bool)
    R4 = cut(B.get('R4M')); DH = cut(B.get('DHC250'))
    ix = B.P['index']['TAIEX_P'].reindex(d).ffill().to_numpy(); bear = bull_line(ix, d)
    OA = cut(B.get('OA')); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    rp = np.full((T, N), np.nan)
    for t in range(T):
        m = U[t] & np.isfinite(R4[t])
        if m.sum() > 50: rp[t, m] = pd.Series(R4[t, m]).rank(pct=True).to_numpy()
    st = U & V & (rp >= 0.9) & (DH >= -0.05) & pool & ~bear[:, None]
    trig = np.zeros((T, N), bool); trig[1:] = st[1:] & ~st[:-1]
    buyok = np.zeros((T, N), bool); buyok[:-1] = np.isfinite(OA[1:]) & ~LU[1:]
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    tE = int(d.searchsorted(END, side='right')) - 1; t0 = int(d.searchsorted(pd.Timestamp('2005-03-01')))
    Cv = np.where(V, Cf, np.nan)

    def run(kind):
        out = []
        for j in range(N):
            bi = np.nonzero(trig[:, j] & buyok[:, j])[0]; si = np.nonzero(exC[:, j])[0] if kind == 'C' else None; nxt = -1
            for t in bi:
                if t < t0 or t <= nxt: continue
                e0 = t + 1
                if kind == 'C':
                    k = np.searchsorted(si, t, side='right'); s = si[k] if k < len(si) else T
                elif kind == 'F20': s = t + 20
                else:
                    dd = np.clip(4 * ATRP[t, j], 0.04, 0.15) if np.isfinite(ATRP[t, j]) else 0.10
                    seg = Cv[e0:min(T, e0 + 251), j]; hi = np.fmax.accumulate(np.where(np.isfinite(seg), seg, -np.inf))
                    hit = np.nonzero(np.isfinite(seg) & (seg < hi * (1 - dd)))[0]; s = e0 + hit[0] if len(hit) else T
                s = min(s, t + 250); e1 = s + 1
                if e1 > tE: break
                g = OAf[e1, j] / OA[e0, j] - 1; nxt = s
                if np.isfinite(g): out.append((d[t], bool(odd[j]), e1 - e0, (1 + g) * SELLC / BUYC - 1, j, e0))
        return pd.DataFrame(out, columns=['t', 'odd', 'hold', 'net', 'j', 'e0'])
    R = {'C TRIX 跌破 0': run('C'), 'ATR 移動停損': run('ATR'), '固定 20 日': run('F20')}
    rng = np.random.default_rng(449); X = R['C TRIX 跌破 0']; hh = rng.permutation(X.hold.to_numpy())
    e1 = np.minimum(X.e0.to_numpy() + hh, T - 1); g = OAf[e1, X.j.to_numpy()] / OA[X.e0.to_numpy(), X.j.to_numpy()] - 1
    R['打亂對照（同進場）'] = pd.DataFrame({'t': X.t, 'odd': X.odd, 'hold': hh, 'net': (1 + g) * SELLC / BUYC - 1}).dropna()
    sets = {'探索：奇數 2005–15': lambda x: x[x.odd & (x.t <= '2015-12-31')], '確認：偶數 2005–2024-11': lambda x: x[~x.odd], '全部 2016–2024-11': lambda x: x[x.t >= '2016-01-01']}

    def summ(x):
        n = x.net; w, l = n[n > 0], n[n <= 0]
        return dict(n=len(x), hold=x.hold.mean(), mean=n.mean(), med=n.median(), win=(n > 0).mean(), pf=w.sum() / -l.sum() if l.sum() < 0 else np.nan,
                    aw=w.mean(), al=l.mean(), lt=(n <= -0.1).mean(), rt=(n >= 0.15).mean(), pday=n.sum() / x.hold.sum())
    L = ['# M-449：營收創高＋距高 ≤ 5%＋T_ld 池＋多空點之上 進場，比較出場（開盤成交、扣約 0.77% 成本、250 日上限）\n',
         '| 資料集 | 出場 | 筆數 | 平均持有 | 每筆淨 | 中位數 | 勝率 | 獲利因子 | 平均賺／賠 | 左尾 ≤ −10% | 右尾 ≥ +15% | 每持有日淨 |', '|' + '---|' * 12]
    res = {}
    for sn, f in sets.items():
        S = {k: summ(f(v)) for k, v in R.items()}
        for k, s in S.items():
            L.append(f"| {sn} | {k} | {s['n']} | {s['hold']:.1f} | {s['mean']:+.2%} | {s['med']:+.2%} | {s['win']:.0%} | {s['pf']:.2f} | {s['aw']:+.1%}／{s['al']:+.1%} | {s['lt']:.1%} | {s['rt']:.1%} | {s['pday']*100:+.3f}% |")
        c = S['C TRIX 跌破 0']
        res[sn] = (c['mean'] - S['打亂對照（同進場）']['mean'], c['pday'] * 100 - max(S['ATR 移動停損']['pday'], S['固定 20 日']['pday']) * 100)
        L.append(f'C − 打亂對照：{res[sn][0]:+.2%}／筆；C 每日效率 − 較佳替代：{res[sn][1]:+.3f} 個百分點')
    k1, k2 = '探索：奇數 2005–15', '確認：偶數 2005–2024-11'
    ok = all(res[k][0] >= 0.01 and res[k][1] >= -0.01 for k in (k1, k2))
    L.append(f"\n**判準：{'通過（登記 L-193）' if ok else '不通過'}**")
    return dict(summary='\n'.join(L) + '\n', headline=f"TRIX 跌破 0 出場第二步：{'通過' if ok else '不通過'}（{res[k1][0]:+.2%}／{res[k2][0]:+.2%}）", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
