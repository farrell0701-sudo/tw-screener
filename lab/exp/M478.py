# M-478：T2（舊 X1）股池改用 QT 穩勢區——訊號層（偶數判定，50 日主口徑）。判準見 registry_M.md M-478。
import sys, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'workbench'), str(LAB / 'kit'), str(LAB / 'core'), str(LAB / 'data')]
import wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

FEE, TAX, SLIP, COST = .00085, .003, .0015, .0077


def main():
    from data import Base
    import engine
    from rank import RankSim
    wb.plt = None
    with contextlib.redirect_stdout(io.StringIO()): wb.init(); um = wb._mask(wb.universe(min_amt_q=0.2, parity='all'))
    d = wb._d(); C = d.C; T = d.T
    B = Base(); S = RankSim(engine.load_spec('x1'), B)
    assert list(B.keys) == list(d.keys)
    Ov, CA, VALID, ATRP, LD, RK, BLK = S.Ov, S.CA, S.VALID, S.ATRP, S.LD, S.RK, S.block
    e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
    cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
    AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100; TL = np.asarray(wb.f('tld').a, np.float64)
    QT = np.isfinite(SP) & np.isfinite(AP) & (((SP >= 10) & (AP < 2.5)) | ((SP >= 30) & (SP < 50) & (AP >= 2.5) & (AP < 4.26)))
    F = {h: wb._fwd(h) for h in (50, 60)}; Bm = {h: np.nanmean(np.where(um, F[h], np.nan), 1) for h in F}
    BEG = int(np.searchsorted(d.dates, pd.Timestamp('2005-01-01'))); END = int(np.searchsorted(d.dates, pd.Timestamp('2024-08-31'), 'right'))
    days = list(range(BEG + 5, END, 5))

    def sim(t0, j):   # T2 原出場（同 O-060 E0）
        if t0 >= T or not VALID[t0, j] or not Ov[t0, j] > 0: return np.nan, np.nan
        px = Ov[t0, j] * (1 + SLIP); hi = px; a = ATRP[t0 - 1, j]
        dd = .04 if not np.isfinite(a) else min(max(a * 4, .04), .15); sig = False
        for t in range(t0, T):
            if sig:
                if VALID[t, j] and not LD[t, j] and Ov[t, j] > 0: return (Ov[t, j] * (1 - SLIP) * (1 - FEE - TAX)) / (px / (1 - FEE)) - 1, t
                continue
            if t - t0 + 1 >= 250: sig = True; continue
            if not VALID[t, j]: continue
            cc = CA[t, j]
            if not np.isfinite(cc): continue
            hi = max(hi, cc)
            if cc < hi * (1 - dd) or (hi >= px * 1.06 and cc < px * 1.005): sig = True
        return np.nan, np.nan

    cand, top = [], []; openu = {k: {} for k in ('P0', 'P1', 'P2', 'P2 無閘門')}
    for t in days:
        dtl = TL[t] - TL[t - 10]
        p2 = np.nonzero(um[t] & QT[t] & np.isfinite(TL[t]) & np.isfinite(dtl))[0]
        sc2 = pd.Series(.5 * pd.Series(TL[t, p2]).rank(pct=True).to_numpy() + .5 * pd.Series(dtl[p2]).rank(pct=True).to_numpy(), index=p2)
        p0 = np.nonzero(np.isfinite(RK[t]))[0]; rk0 = pd.Series(RK[t, p0], index=p0)
        pools = {'P0': (p0, rk0.sort_values().index), 'P1': (p0[QT[t, p0]], rk0[QT[t, p0]].sort_values().index), 'P2': (p2, sc2.sort_values(ascending=False).index)}
        gated = not BLK[t]
        use = ({k: v for k, v in pools.items()} if gated else {}) | {'P2 無閘門': pools['P2']}
        for k, (mem, order) in use.items():
            for j in mem:
                if np.isfinite(F[50][t, j]):
                    cand.append((k, t, j, d.parity[j], F[50][t, j] - Bm[50][t], F[50][t, j] - COST, F[60][t, j] - Bm[60][t] if np.isfinite(F[60][t, j]) else np.nan, k == 'P0' and QT[t, j]))
            n = 0
            for j in order:
                if n >= 6: break
                n += 1
                if openu[k].get(j, -1) > t: continue
                r, te = sim(t + 1, j)
                if np.isfinite(r): openu[k][j] = te; top.append((k, t, j, d.parity[j], r))
        if gated:
            cand.append(('_cov', t, len(pools['P0'][0]), len(pools['P1'][0]), len(pools['P2'][0]), 0, 0, 0))
    D = pd.DataFrame([c for c in cand if c[0] != '_cov'], columns=['pool', 't', 'j', 'par', 'x50', 'r50', 'x60', 'inQT'])
    Cv = pd.DataFrame([c[1:5] for c in cand if c[0] == '_cov'], columns=['t', 'n0', 'n1', 'n2'])
    Tp = pd.DataFrame(top, columns=['pool', 't', 'j', 'par', 'r'])
    for X in (D, Tp, Cv): X['yr'] = pd.DatetimeIndex(d.dates[X.t]).year
    D['期'] = np.where(D.yr < 2016, '2005–15', '2016–24'); Tp['期'] = np.where(Tp.yr < 2016, '2005–15', '2016–24')
    D['ltail'] = (D.r50 <= -.2).astype(float); D['rt'] = (D.r50 >= .3).astype(float)
    rng = np.random.default_rng(1)

    def boot(E, a, col):
        ys = np.unique(E.yr); by = {y: E[E.yr == y] for y in ys}; bs = []
        for _ in range(1000):
            Z = pd.concat([by[y] for y in rng.choice(ys, len(ys))]); bs.append(Z[Z.pool == a][col].mean() - Z[Z.pool == 'P0'][col].mean())
        return np.quantile(bs, .025), np.quantile(bs, .975)

    def ctab(E):
        return E.groupby('pool').apply(lambda g: pd.Series({'筆數': len(g), '50日超額': g.x50.mean(), '50日左尾': g.ltail.mean(), '50日右尾': g.rt.mean(), '淨勝率': (g.r50 > 0).mean(),
            '2005–15': g[g.期 == '2005–15'].x50.mean(), '2016–24': g[g.期 == '2016–24'].x50.mean(), '60日超額（對照）': g.x60.mean()})).reindex(['P0', 'P1', 'P2', 'P2 無閘門'])

    def ttab(E):
        return E.groupby('pool').apply(lambda g: pd.Series({'筆數': len(g), '每筆平均': g.r.mean(), '中位': g.r.median(), '勝率': (g.r > 0).mean(), '≤−10%': (g.r <= -.1).mean(), '≥+20%': (g.r >= .2).mean(),
            '2005–15': g[g.期 == '2005–15'].r.mean(), '2016–24': g[g.期 == '2016–24'].r.mean()})).reindex(['P0', 'P1', 'P2', 'P2 無閘門'])
    res = {}
    for nm, par in (('偶數', 0), ('奇數', 1)):
        E, Q = D[D.par == par], Tp[Tp.par == par]; ct, tt = ctab(E), ttab(Q); r = dict(ct=ct, tt=tt)
        p0 = E[E.pool == 'P0']; ex = p0[~p0.inQT]; kp = p0[p0.inQT]; r['ex_lt'], r['kp_lt'] = ex.ltail.mean(), kp.ltail.mean()
        for a in ('P1', 'P2'):
            r[a] = dict(lt=ct.loc[a, '50日左尾'] - ct.loc['P0', '50日左尾'], x=ct.loc[a, '50日超額'] - ct.loc['P0', '50日超額'],
                        e=ct.loc[a, '2005–15'] - ct.loc['P0', '2005–15'], l=ct.loc[a, '2016–24'] - ct.loc['P0', '2016–24'],
                        tr=tt.loc[a, '每筆平均'] - tt.loc['P0', '每筆平均'], tl=tt.loc[a, '≤−10%'] - tt.loc['P0', '≤−10%'], ci=boot(E[E.pool.isin(['P0', a])], a, 'x50'), cil=boot(E[E.pool.isin(['P0', a])], a, 'ltail'))
        res[nm] = r
    e = res['偶數']
    c = {}
    c['P1'] = [e['P1']['lt'] <= -.015, e['P1']['x'] >= -.003 and e['P1']['e'] >= -.005 and e['P1']['l'] >= -.005, e['ex_lt'] >= 2 * e['kp_lt'], e['P1']['tr'] >= -.005 and e['P1']['tl'] < 0]
    c['P2'] = [e['P2']['lt'] <= -.015, e['P2']['x'] >= -.003 and e['P2']['e'] >= -.005 and e['P2']['l'] >= -.005, None, e['P2']['tr'] >= -.005 and e['P2']['tl'] < 0]
    v1 = '提名 L 系列（T2 股池 ∩ QT）' if all(c['P1']) else '不提名'; v2 = '提名 L 系列（QT 取代）' if all(x for x in c['P2'] if x is not None) else '不提名'
    ok = lambda b: '—' if b is None else ('✓' if b else '✗')
    L = ['# M-478 結果：T2 股池改用 QT 穩勢區（偶數判定，50 日主口徑）\n', f'**P1（交集）：{v1}；P2（取代）：{v2}**\n', '| 判準（偶數） | P1 | 通過 | P2 | 通過 |', '|---|---|---|---|---|']
    L.append(f"| 1 左尾 ≤ P0 − 1.5 點 | {e['P1']['lt'] * 100:+.2f} 點（區間 {e['P1']['cil'][0] * 100:+.2f}～{e['P1']['cil'][1] * 100:+.2f}） | {ok(c['P1'][0])} | {e['P2']['lt'] * 100:+.2f} 點（{e['P2']['cil'][0] * 100:+.2f}～{e['P2']['cil'][1] * 100:+.2f}） | {ok(c['P2'][0])} |")
    L.append(f"| 2 超額 ≥ P0 − 0.3、兩期 ≥ −0.5 | {e['P1']['x']:+.2%}（{e['P1']['ci'][0]:+.2%}～{e['P1']['ci'][1]:+.2%}）；{e['P1']['e']:+.2%}／{e['P1']['l']:+.2%} | {ok(c['P1'][1])} | {e['P2']['x']:+.2%}（{e['P2']['ci'][0]:+.2%}～{e['P2']['ci'][1]:+.2%}）；{e['P2']['e']:+.2%}／{e['P2']['l']:+.2%} | {ok(c['P2'][1])} |")
    L.append(f"| 3 被剔除者左尾 ≥ 2× 留下者 | {e['ex_lt']:.1%} vs {e['kp_lt']:.1%}（{e['ex_lt'] / max(e['kp_lt'], 1e-9):.1f} 倍） | {ok(c['P1'][2])} | — | — |")
    L.append(f"| 4 前 6 名 T2 出場：每筆 ≥ P0 − 0.5、≤−10% 較低 | {e['P1']['tr']:+.2%}；{e['P1']['tl'] * 100:+.1f} 點 | {ok(c['P1'][3])} | {e['P2']['tr']:+.2%}；{e['P2']['tl'] * 100:+.1f} 點 | {ok(c['P2'][3])} |")
    cov = Cv[Cv.yr >= 0]
    L.append(f"\n覆蓋（只報告；可交易取樣日 {len(cov)} 個）：候選 ≥6 檔的比例 P0 {(cov.n0 >= 6).mean():.0%}、P1 {(cov.n1 >= 6).mean():.0%}、P2 {(cov.n2 >= 6).mean():.0%}；候選中位數 {cov.n0.median():.0f}／{cov.n1.median():.0f}／{cov.n2.median():.0f}（含奇偶）\n")
    for nm in ('偶數', '奇數'):
        L.append(f'## {nm}：候選層\n' + res[nm]['ct'].to_markdown(floatfmt='.3f'))
        L.append(f'\n## {nm}：前 6 名（T2 原出場，單筆）\n' + res[nm]['tt'].to_markdown(floatfmt='.3f'))
        L.append(f"\n{nm}：P0 中被 QT 剔除者 50 日左尾 {res[nm]['ex_lt']:.1%} vs 留下者 {res[nm]['kp_lt']:.1%}\n")
    out = LAB / 'results' / 'M478'; out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); pools = ['P0', 'P1', 'P2', 'P2 無閘門']; COL = ['#9c9c9c', '#257de0', '#2ca58d', '#a6d8cb']; x = np.arange(2)
    for k, (key, col, ttl, sc) in enumerate((('ct', '50日超額', '候選層 50 日超額（%）', 100), ('ct', '50日左尾', '候選層 50 日左尾 ≤−20%（%）', 100), ('tt', '每筆平均', '前 6 名 T2 出場每筆平均（%）', 100))):
        a = ax[k]
        for i, p in enumerate(pools):
            v = [res[n][key].loc[p, col] * sc for n in ('偶數', '奇數')]; a.bar(x + (i - 1.5) * .2, v, .19, color=COL[i], label=p)
            for xx, vv in zip(x + (i - 1.5) * .2, v): a.text(xx, vv, f'{vv:.1f}', ha='center', va='bottom', fontsize=7)
        a.set_xticks(x); a.set_xticklabels(['偶數（確認）', '奇數（對照）']); a.set_title(ttl)
        if k == 0: a.legend(frameon=False, fontsize=8)
    fig.suptitle(f'M-478 T2 股池 × QT：P1 {v1}；P2 {v2}', x=.01, ha='left', fontsize=11); fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(out / '圖_M478.png', dpi=140)
    return dict(summary='\n'.join(L), headline=f"P1 {v1}、P2 {v2}：偶數 P1 左尾 {e['P1']['lt'] * 100:+.1f} 點、超額 {e['P1']['x']:+.2%}、前 6 名 {e['P1']['tr']:+.2%}")


if __name__ == '__main__':
    print(main()['summary'])
