# M-447：M-446 ＋ T_ld 池 ＋ 大盤多空點之上。判準見 registry_M.md M-447。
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
    sell, buy, _, _ = turns(TRIX); del TRIX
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
    trades = []; alt = []
    for j in range(N):
        bi = np.nonzero(cond[:, j] & buy[:, j] & buyok[:, j])[0]; si = np.nonzero(sell[:, j])[0]; dn = np.nonzero(~up[:, j])[0]
        nxt = -1
        for t in bi:
            if t < t0 or t <= nxt: continue
            k = np.searchsorted(si, t, side='right')
            if k >= len(si): break
            s = si[k]; e0, e1 = t + 1, s + 1
            if e1 > tE: break
            g = OAf[e1, j] / OA[e0, j] - 1; net = (1 + g) * SELLC / BUYC - 1
            trades.append((d[t], bool(odd[j]), e1 - e0, g, net, net - ubm(e0, e1)))
            bdn = np.nonzero(bear)[0]; k2 = np.searchsorted(bdn, t, side='right'); dn = bdn; s2 = min(s, dn[k2]) if k2 < len(dn) else s; a1 = s2 + 1
            if a1 <= tE: g2 = OAf[a1, j] / OA[e0, j] - 1; alt.append((d[t], bool(odd[j]), a1 - e0, g2, (1 + g2) * SELLC / BUYC - 1))
            nxt = s
    Tr = pd.DataFrame(trades, columns=['t', 'odd', 'hold', 'gross', 'net', 'ex']); Al = pd.DataFrame(alt, columns=['t', 'odd', 'hold', 'gross', 'net'])
    rng = np.random.default_rng(447)
    ci, cj = np.nonzero(cond & buyok); keep = (ci >= t0); ci, cj = ci[keep], cj[keep]
    sets = {'探索：奇數 2005–15': lambda x: x[x.odd & (x.t <= '2015-12-31')], '確認：偶數 2005–2024-11': lambda x: x[~x.odd], '全部 2016–2024-11': lambda x: x[x.t >= '2016-01-01']}
    cmask = {'探索：奇數 2005–15': odd[cj] & (d[ci] <= '2015-12-31'), '確認：偶數 2005–2024-11': ~odd[cj], '全部 2016–2024-11': d[ci] >= '2016-01-01'}

    def summ(x):
        n = x.net; w, l = n[n > 0], n[n <= 0]; yrs = max((x.t.max() - x.t.min()).days / 365.25, 1)
        return dict(n=len(x), py=len(x) / yrs, hold=x.hold.mean(), sum=n.sum(), mean=n.mean(), med=n.median(), win=(n > 0).mean(),
                    pf=w.sum() / -l.sum() if len(l) and l.sum() < 0 else np.nan, aw=w.mean(), al=l.mean(), lt=(n <= -0.1).mean(), rt=(n >= 0.15).mean(), gross=x.gross.mean())
    L = ['# M-447：TRIX 買點進、賣點出（T_ld 池、大盤在多空點之上、Supertrend(10,3) 多方 ≥ 10 日才進；開盤成交、扣來回約 0.77% 成本）\n',
         '| 資料集 | 版本 | 筆數 | 每年筆數 | 平均持有日 | 淨報酬加總 | 每筆平均 | 中位數 | 勝率 | 獲利因子 | 平均賺／平均賠 | 左尾 ≤ −10% | 右尾 ≥ +15% | 未扣成本平均 | 超額平均 |', '|' + '---|' * 15]
    res = {}
    for sn, f in sets.items():
        X = f(Tr); A = f(Al); m = cmask[sn]; ii = np.nonzero(m)[0]; pick = rng.choice(ii, size=len(X), replace=len(ii) < len(X))
        hh = rng.permutation(X.hold.to_numpy()); a, b = ci[pick] + 1, np.minimum(ci[pick] + 1 + hh, T - 1)
        g = OAf[b, cj[pick]] / OA[a, cj[pick]] - 1; Ctl = pd.DataFrame({'t': d[ci[pick]], 'hold': hh, 'gross': g, 'net': (1 + g) * SELLC / BUYC - 1}).dropna()
        for lab, x in (('TRIX 進出', X), ('隨機對照', Ctl), ('參考：賣點或大盤跌破多空點出', A)):
            s = summ(x); ex = f"{X.ex.mean():+.2%}" if lab == 'TRIX 進出' else '—'
            L.append(f"| {sn} | {lab} | {s['n']} | {s['py']:.0f} | {s['hold']:.1f} | {s['sum']:+.0%} | {s['mean']:+.2%} | {s['med']:+.2%} | {s['win']:.0%} | {s['pf']:.2f} | {s['aw']:+.1%}／{s['al']:+.1%} | {s['lt']:.1%} | {s['rt']:.1%} | {s['gross']:+.2%} | {ex} |")
        sx, sc = summ(X), summ(Ctl); res[sn] = (sx['mean'] - sc['mean'], sx['pf'] > sc['pf'])
    k1, k2 = '探索：奇數 2005–15', '確認：偶數 2005–2024-11'
    ok = all(res[k][0] >= 0.01 and res[k][1] for k in (k1, k2))
    L.append(f"\n每筆平均 − 對照：" + '、'.join(f'{k} {v[0]:+.2%}（獲利因子{"較高" if v[1] else "不高"}）' for k, v in res.items()))
    L.append(f"\n**判準：{'提名' if ok else '不提名'}**")
    L.append('\n註：「淨報酬加總」是每筆報酬直接相加（使用者問的數字），不是資金曲線；同時持有多檔時不能直接當成帳戶報酬。')
    return dict(summary='\n'.join(L) + '\n', headline=f"TRIX 進出逐筆：{'提名' if ok else '不提名'}（{res[k1][0]:+.2%}／{res[k2][0]:+.2%}）", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
