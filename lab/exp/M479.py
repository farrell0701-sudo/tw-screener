# M-479：T2（舊 X1）剔過熱依波動拆開——H1 高波動收緊（A 0.6～0.8 vs B ≤0.6）、H2 低波動放寬（H >0.8 vs A∪B）。判準見 registry_M.md M-479。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base, sig_for
from M403 import nw
from M475 import block_ci

END = pd.Timestamp('2024-11-24'); H = 50; COST = 0.0077; VCUT = 0.0324


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool) & V; LU = np.asarray(B.get('LUL'), bool)
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).bfill().to_numpy()
    Cv = np.where(V & (Cf > 0), Cf, np.nan)
    odd = pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 1).to_numpy()
    sa = sig_for(B, {'x_hot': False}); s8 = sig_for(B, None); s6 = sig_for(B, {'hot_q': 0.6})
    ca = np.isfinite(np.asarray(sa['RKX'])); c8 = np.isfinite(np.asarray(s8['RKX'])); c6 = np.isfinite(np.asarray(s6['RKX']))
    assert not (c6 & ~c8).any() and not (c8 & ~ca).any()
    ATRP = np.asarray(s8['ATRP'], np.float64)
    below = s8['daily']['below'].reindex(d).fillna(True).to_numpy(bool)
    ok_t = (~below) & (d >= '2005-01-01') & (d <= END); ok_t[-(H + 2):] = False
    X = np.full((T, N), np.nan); X[:-(H + 1)] = OAf[H + 1:]; E_ = np.full((T, N), np.nan); E_[:-1] = OA[1:]
    with np.errstate(all='ignore'): fw = np.clip(X / E_ - 1, -0.9, 3)
    bad = np.zeros((T, N), bool); bad[:-1] = LU[1:]; fw[bad] = np.nan
    bm = np.nanmean(np.where(U, fw, np.nan), axis=1)
    rows = []
    for t in np.nonzero(ok_t)[0]:
        for j in np.nonzero(ca[t])[0]:
            if not np.isfinite(fw[t, j]) or not np.isfinite(ATRP[t, j]): continue
            px = OA[t + 1, j]; s = min(max(4 * ATRP[t, j], 0.04), 0.15); hi = Cv[t + 1, j]; ex = None
            for i in range(t + 1, min(T - 1, t + 1 + H)):
                c = Cv[i, j]
                if not np.isfinite(c): continue
                hi = max(hi, c) if np.isfinite(hi) else c
                if c < hi * (1 - s) or (hi >= px * 1.06 and c < px * 1.005): ex = OAf[i + 1, j]; break
            if ex is None: ex = OAf[min(T - 1, t + 1 + H), j]
            g = 'H' if not c8[t, j] else ('A' if not c6[t, j] else 'B')
            rows.append((t, j, g, ATRP[t, j], fw[t, j] - bm[t], fw[t, j] - COST, ex / px - 1 - COST))
    D = pd.DataFrame(rows, columns=['t', 'j', 'g', 'atr', 'x50', 'r50', 'rs'])
    D['date'] = d[D.t]; D['odd'] = odd[D.j]; D['ys'] = np.where(D.date <= '2015-12-31', '2005–15', '2016–24')
    D.to_pickle(LAB / 'cache/M479_events.pkl')
    r = judge(D); med = float(D.atr.median()); r2 = judge(D, med, f'敏感度（候選 ATR% 中位數 {med:.2%}，不列判準）')
    r['summary'] += '\n---\n' + r2['summary'].replace('**H1', '**（敏感度）H1'); return r


def agg(g): return pd.Series({'筆數': len(g), '50日超額': g.x50.mean(), '含停損每筆': g.rs.mean(), '含停損中位': g.rs.median(),
                              '左尾 50日≤−20%': (g.r50 <= -0.2).mean(), '左尾 停損≤−10%': (g.rs <= -0.1).mean(), '右尾 50日≥+30%': (g.r50 >= 0.3).mean(), '右尾 停損≥+20%': (g.rs >= 0.2).mean()})


def diff(a, b, col):
    a = a.groupby(a.date.dt.to_period('M'))[col].mean(); b = b.groupby(b.date.dt.to_period('M'))[col].mean()
    x = (a - b).dropna(); return x.mean(), (nw(x.to_numpy(), 3)[1] if len(x) > 10 else np.nan), block_ci(x.to_numpy())


def judge(D, vcut=VCUT, tag='主（ATR% 3.24%）'):
    D = D.assign(v=np.where(D.atr >= vcut, '高波動', '低波動'))
    sets = {'探索：奇數 2005–15': D[D.odd & (D.date <= '2015-12-31')], '確認：偶數 2005–2024-11': D[~D.odd],
            '附：奇數 2016–24': D[D.odd & (D.date >= '2016-01-01')], '附：偶數 2005–15': D[~D.odd & (D.date <= '2015-12-31')], '附：偶數 2016–24': D[~D.odd & (D.date >= '2016-01-01')]}
    L = [f'\n# 切點：{tag}\n']; R = {}
    for nm, S in sets.items():
        for v in ('高波動', '低波動'):
            Sv = S[S.v == v]; tb = Sv.groupby('g').apply(agg).reindex(['H', 'A', 'B']); tb.loc['A∪B'] = agg(Sv[Sv.g != 'H'])
            L += [f'\n## {nm}｜{v}\n', tb.to_markdown(floatfmt='.4f')]
            h1 = diff(Sv[Sv.g == 'A'], Sv[Sv.g == 'B'], 'rs'); h1x = diff(Sv[Sv.g == 'A'], Sv[Sv.g == 'B'], 'x50')
            h2 = diff(Sv[Sv.g == 'H'], Sv[Sv.g != 'H'], 'rs'); h2x = diff(Sv[Sv.g == 'H'], Sv[Sv.g != 'H'], 'x50')
            lt = Sv.rs <= -0.1
            L.append(f'\nA − B：含停損 {h1[0]:+.2%}（t {h1[1]:.1f}，[{h1[2][0]:+.2%}，{h1[2][1]:+.2%}]）、50 日超額 {h1x[0]:+.2%}；'
                     f'H − (A∪B)：含停損 {h2[0]:+.2%}（t {h2[1]:.1f}，[{h2[2][0]:+.2%}，{h2[2][1]:+.2%}]）、50 日超額 {h2x[0]:+.2%}；'
                     f'A 占事件 {(Sv.g == "A").mean():.0%}／占含停損左尾 {((Sv.g == "A") & lt).sum() / max(1, lt.sum()):.0%}；H 占事件 {(Sv.g == "H").mean():.0%}／占左尾 {((Sv.g == "H") & lt).sum() / max(1, lt.sum()):.0%}')
            R[(nm, v)] = (tb, h1, h1x, h2, h2x)
    def h1_ok(k, conf):
        tb, h1, h1x, _, _ = R[k]; A_, B_ = tb.loc['A'], tb.loc['B']
        if conf: return h1[0] <= -0.005 and h1[2][1] < 0 and h1x[0] < 0
        lu = A_['左尾 停損≤−10%'] - B_['左尾 停損≤−10%']; ru = A_['右尾 停損≥+20%'] - B_['右尾 停損≥+20%']
        return h1[0] <= -0.01 and lu >= 0 and ru <= lu
    def h2_ok(k, conf):
        tb, _, _, h2, h2x = R[k]; Hh, AB = tb.loc['H'], tb.loc['A∪B']
        ok = h2[0] >= -0.0025 and Hh['左尾 50日≤−20%'] <= AB['左尾 50日≤−20%'] + 0.02 and Hh['左尾 停損≤−10%'] <= AB['左尾 停損≤−10%'] + 0.02
        return ok and (h2[2][0] > -0.01 and h2x[0] >= -0.0025 if conf else True)
    e, c = '探索：奇數 2005–15', '確認：偶數 2005–2024-11'
    n1, n2 = h1_ok((e, '高波動'), False), h2_ok((e, '低波動'), False); f1, f2 = h1_ok((c, '高波動'), True), h2_ok((c, '低波動'), True)
    v1 = ('探索提名、' + ('確認通過' if f1 else '確認不通過')) if n1 else '探索不提名'; v2 = ('探索提名、' + ('確認通過' if f2 else '確認不通過')) if n2 else '探索不提名'
    L.insert(1, f'**H1 高波動收緊：{v1}；H2 低波動放寬：{v2}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=f'H1 {v1}、H2 {v2}', n_variants=0)


if __name__ == '__main__':
    r = main(); print(r['summary'])
