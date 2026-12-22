# M-490：O-109 確認——奇數代碼算訊號、偶數代碼看報酬；循環平移檢定。判準見 registry_M.md M-490。
import sys, copy, warnings
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('workbench', 'kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
warnings.filterwarnings('ignore')
S0, SEND, SPLIT, LAST, H, NB = pd.Timestamp('2005-02-01'), pd.Timestamp('2024-08-23'), pd.Timestamp('2016-01-01'), pd.Timestamp('2024-11-22'), 20, 2000
pp = lambda x: '—' if not np.isfinite(x) else f'{x * 100:+.2f}'


class Half(full.FullSim):
    par = 0
    def lists(self, t): c = super().lists(t); return c[self.PAR[c] == self.par]


def main():
    B = Base(); d = B.dates; T = len(d)
    PAR = pd.to_numeric(pd.Series(B.keys.astype(str)).str.extract(r'^(\d+)')[0], errors='coerce').fillna(0).astype(int).to_numpy() % 2
    U, V, DH, R4 = np.asarray(B.get('U'), bool), np.asarray(B.get('VALID'), bool), np.asarray(B.get('DHC250'), float), np.asarray(B.get('R4M'), float); NH = V & np.isfinite(DH) & (DH >= -.05); Cf = np.asarray(B.get('CAff'), float)
    idx = np.arange(int(d.searchsorted(S0)), int(d.searchsorted(SEND, 'right'))); D = d[idx]; ex = np.asarray(D < SPLIT); n = len(idx); assert d[idx[-1] + 1 + H] <= LAST
    pool, L, S, tgt, past = {}, {}, {}, {}, {}
    for h in (0, 1):
        M = np.zeros_like(U)
        for t in range(T):
            j = np.nonzero(U[t] & np.isfinite(R4[t]) & (PAR == h))[0]
            if len(j) > 25: M[t, j[R4[t, j] >= np.quantile(R4[t, j], .9)]] = True
        M &= V; pool[h] = M; sz = M.sum(1); S[h] = np.where(sz >= 10, (M & NH).sum(1) / np.maximum(sz, 1), 0.); L[h] = pd.Series(S[h]).rolling(250, min_periods=200).rank(pct=True).to_numpy()
        spec = copy.deepcopy(engine.load_spec('x_dh5')); spec['weight']['min_n'] = 5; s = Half(spec, B); s.par, s.PAR = h, PAR
        w = np.cumprod(1 + pd.concat([s.path(p, 1000)[0] for p in range(20)], axis=1).fillna(0).mean(axis=1).reindex(d).fillna(0).to_numpy())
        tgt[h] = {'X1': w[idx + 1 + H] / w[idx + 1] - 1, '營收池': np.array([np.nanmean(Cf[t + 1 + H, M[t]] / Cf[t + 1, M[t]] - 1) if M[t].any() else np.nan for t in idx])}
        past[h] = np.array([np.nanmean(Cf[t, M[t]] / Cf[t - 10, M[t]] - 1) if M[t].any() else np.nan for t in idx])
    rng = np.random.default_rng(5); nb = int(np.ceil(n / 60)); BI = [((rng.integers(0, n - 60, nb)[:, None] + np.arange(60)).ravel()[:n]) for _ in range(NB)]
    def sig(h, th=.8, k=10): dl = np.r_[np.full(k, np.nan), S[h][k:] - S[h][:-k]]; l, x = L[h][idx], dl[idx]; return (l >= th) & (x <= 0), (l >= th) & (x > 0)
    df = lambda y, a, b, m=slice(None): np.nanmean(y[m][a[m]]) - np.nanmean(y[m][b[m]])
    def ci(y, a, b): return np.nanpercentile([df(y, a, b, i) for i in BI if a[i].any() and b[i].any()], [2.5, 97.5])
    def shift(y, a, b):
        obs = df(y, a, b); z = np.array([df(y, np.roll(a, k), np.roll(b, k)) for k in range(60, n - 60)]); return (z <= obs).mean(), z.std()
    out = ['# M-490：營收池近高占比高檔下降 → X1 偏弱（奇數訊號 → 偶數報酬）\n', '@@']; rows = []; res = {}; al = np.ones(n, bool)
    for nm, hs, ht in (('奇→偶（主）', 1, 0), ('偶→奇（反向）', 0, 1)):
        a, b = sig(hs)
        for t, y in tgt[ht].items():
            c = ci(y, a, b); p, sd = shift(y, a, b); r = res[(nm, t)] = dict(d=(df(y, a, b, ex), df(y, a, b, ~ex)), c=c, p=p, hd=(np.nanmean(y[a & ex]), np.nanmean(y[a & ~ex])))
            q = lambda m: f'{pp(np.nanmean(y[m & ex]))}／{pp(np.nanmean(y[m & ~ex]))}'
            rows.append({'方向': nm, '目標': t, 'HD 天數': f'{(a & ex).sum()}／{(a & ~ex).sum()}', 'HD 報酬': q(a), 'HU 報酬': q(b), '全部日子': q(al), 'HD−HU': f'{pp(r["d"][0])}／{pp(r["d"][1])}', '95%區間': f'{pp(c[0])}～{pp(c[1])}', 'HD−其餘': f'{pp(df(y, a, ~a, ex))}／{pp(df(y, a, ~a, ~ex))}', '平移 p': f'{p:.1%}'})
    out += ['## 主表（20 日，點；2005–15／2016–24）\n', pd.DataFrame(rows).to_markdown(index=False)]
    y = tgt[0]['X1']; yr = tgt[0]['營收池']; v = []
    for th in (.7, .8, .9):
        for k in (5, 10, 20): a, b = sig(1, th, k); v.append({'高檔門檻': th, '變化日數': k, 'HD 天數': int(a.sum()), 'X1e': f'{pp(df(y, a, b, ex))}／{pp(df(y, a, b, ~ex))}', 'X1e HD 本身': f'{pp(np.nanmean(y[a & ex]))}／{pp(np.nanmean(y[a & ~ex]))}', 'Re': f'{pp(df(yr, a, b, ex))}／{pp(df(yr, a, b, ~ex))}', 'X1e 平移 p': f'{shift(y, a, b)[0]:.1%}'})
    out += ['\n## 參數（奇→偶，HD − HU）\n', pd.DataFrame(v).to_markdown(index=False)]
    a, b = sig(1); yy = np.asarray(D.year); e = {}
    for nn, m in (('全期', al), ('排除 2008', yy != 2008), ('排除 2013～2014', ~np.isin(yy, (2013, 2014))), ('排除 2008 與 2021', ~np.isin(yy, (2008, 2021)))): e[nn] = f'X1e {pp(df(y, a, b, m))}、Re {pp(df(yr, a, b, m))}'
    out += ['\n## 排除年份（全期 HD − HU）\n'] + [f'- {k}：{x}' for k, x in e.items()]
    def seg(m): k = np.nonzero(m)[0]; return k[np.r_[True, np.diff(k) > 20]]
    out.append('\n## 以段計（每段第一天）\n')
    for nn, m in (('HD', a), ('HU', b)):
        k = seg(m); out.append(f'- {nn}：{len(k)} 段，X1e 平均 {pp(np.nanmean(y[k]))}（標準誤 {np.nanstd(y[k], ddof=1) / len(k) ** .5 * 100:.2f}）、為負 {(y[k] < 0).mean():.0%}；兩期 {pp(np.nanmean(y[k[ex[k]]]))}／{pp(np.nanmean(y[k[~ex[k]]]))}')
    out.append(f'- 全部日子 X1e 平均 {pp(np.nanmean(y))}、為負 {(y < 0).mean():.0%}')
    hi = (a | b) & np.isfinite(past[0]) & np.isfinite(y); X = np.column_stack([np.ones(hi.sum()), a[hi], past[1][hi]]); be = np.linalg.lstsq(X, y[hi], rcond=None)[0]; b0 = np.linalg.lstsq(X[:, :2], y[hi], rcond=None)[0]
    out += [f'\n## 控制池子過去 10 日報酬（高檔日內迴歸）\n\n- 下降的係數 {pp(b0[1])} → 控制後 {pp(be[1])}；過去 10 日報酬每 +1 點，之後 {be[2]:+.2f} 點']
    a0, b0_ = sig(0); out.append(f'\n奇偶訊號一致度：占比相關 {np.corrcoef(S[1][idx], S[0][idx])[0, 1]:.2f}；奇數 HD 日中偶數也是 HD {(a & a0).sum() / a.sum():.0%}')
    out.append('\n逐年 X1e（HD − HU）：' + '、'.join(f'{q} {pp(df(y, a, b, yy == q))}' for q in sorted(set(yy)) if (a & (yy == q)).sum() >= 5 and (b & (yy == q)).sum() >= 5))
    m1, m2 = res[('奇→偶（主）', 'X1')], res[('奇→偶（主）', '營收池')]; j1 = all(max(m['d']) <= -.01 and m['c'][1] < 0 for m in (m1, m2)); j2 = m1['p'] <= .017; j3 = max(m1['hd']) <= 0; k = lambda z: '✓' if z else '✗'
    out[1] = f'- 判準 1 重現：{k(j1)}\n- 判準 2 平移（X1e p {m1["p"]:.1%}，門檻 1.7%）：{k(j2)}\n- 判準 3 HD 本身 ≤ 0（{pp(m1["hd"][0])}／{pp(m1["hd"][1])}）：{k(j3)}\n'
    main.X = dict(D=D, ex=ex, sig=sig, tgt=tgt, yy=yy, seg=seg, BI=BI, idx=idx, mi=np.cumprod(1 + np.asarray(B.get('TAIEX_TR_RET'), float)), df=df, shift=shift)      # 供 M490_check.py
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline=f'重現{k(j1)} 平移{k(j2)} 可停手{k(j3)}：X1e HD−HU {pp(m1["d"][0])}／{pp(m1["d"][1])}、p {m1["p"]:.1%}')


if __name__ == '__main__': print(main()['summary'])
