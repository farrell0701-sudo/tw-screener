# L-176：X 組合層回撤控制——跌破 H−3% 滿 5 日且 ≤ H−4% → 曝險 m；影子淨值創 N 日新高（或回到 H−3%）→ 恢復；可重複出場。5 個變體。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank, evalu as E
import L171, M263
from L165 import SEEDS, NP, END, SEGS, seg

C_OUT, C_IN = 0.00535, 0.00235


def overlay(r, m, rule):
    x = r.values; n = len(x); eq = np.cumprod(1 + x); out = np.zeros(n); e = np.ones(n)
    state = 1.0; pend = {}; H = eq[0]; cnt = 0; ev = []; cur = None; Hx = None
    for i in range(n):
        c = 0.0
        if i in pend:
            new = pend.pop(i)
            if new != state: c = (C_OUT if new < state else C_IN) * abs(state - new)
            state = new
        e[i] = state; out[i] = state * x[i] - c
        busy = bool(pend)
        if state == 1.0 and not busy:
            H = max(H, eq[i]); dd = eq[i] / H - 1
            cnt = cnt + 1 if dd <= -0.03 else 0
            if cnt > 5 and dd <= -0.04:
                pend[i + 2] = m; cur = dict(t=i, out=i + 2); ev.append(cur); Hx = H; cnt = 0
        elif state < 1.0 and not busy and cur is not None and i >= cur['out']:
            if rule == 'RP': ok = eq[i] >= Hx * 0.97
            else: N = int(rule[1:]); ok = i >= N and eq[i] >= eq[i - N:i].max()
            if ok: pend[i + 2] = 1.0; cur['back'] = i + 2; H = eq[i]; cnt = 0
    return pd.Series(out, index=r.index), e, ev


def main():
    B = Base(); S = L171.XFix(B); d = pd.DatetimeIndex(B.dates)
    trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).loc[:END]
    XP = [S.path(p, ('all', 10, 1.0), 'E1', sb)[0] for sb in SEEDS for p in range(NP)]
    CFG = {'m=0.2 R20（主）': (0.2, 'R20'), 'm=0.2 R10': (0.2, 'R10'), 'm=0.2 R40': (0.2, 'R40'), 'm=0.2 RP': (0.2, 'RP'), 'm=0 R20': (0.0, 'R20')}
    V = {}; ST = {}; EV = {}; yrs = len(XP[0]) / 252
    for k, (m, rule) in CFG.items():
        res = [overlay(p, m, rule) for p in XP]; V[k] = [a for a, _, _ in res]; ev = [x for _, _, es in res for x in es]; EV[k] = res
        nb = [x for x in ev if 'back' in x]
        ST[k] = dict(f=len(ev) / len(XP) / yrs, days=np.mean([x['back'] - x['out'] for x in nb]) if nb else np.nan, exp=np.mean([e.mean() for _, e, _ in res]))
    tx = seg(XP, trp); xm = E.path_mean(XP)
    T = {'X 單獨（E1）': tx}
    for k, v in V.items(): T[k] = seg(v, trp)
    L = ['# L-176：X 組合層回撤控制——確認止跌才回來（3 組種子 × 100 路徑中位數；到 2024-12-31）\n']
    L.append('| 版本 | ' + ' | '.join(SEGS) + ' |'); L.append('|' + '---|' * (len(SEGS) + 1))
    for k, t in T.items(): L.append(f'| {k} | ' + ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}" for s in SEGS) + ' |')
    L.append('\n格式：年化／最大回撤／Calmar。\n')
    L.append('| 版本 | ΔCalmar 2005–15 | 2016–20 | 2021–24 | 2016–24 | P | Δ回撤 2005–15 | 種子方向 | 判定 |'); L.append('|---|---|---|---|---|---|---|---|---|')
    J = {}
    for k, v in V.items():
        t = T[k]; dc = {s: t.loc[s, 'Calmar'] - tx.loc[s, 'Calmar'] for s in SEGS}
        pv = E.boot_p(E.path_mean(v), xm, lo='2016-01-01', hi='2024-12-31'); ddd = t.loc['2005–15', '回撤'] - tx.loc['2005–15', '回撤']; sd = []
        for kx in range(len(SEEDS)):
            sl = slice(kx * NP, (kx + 1) * NP); a, b = seg(v[sl], trp), seg(XP[sl], trp)
            sd.append(''.join('+' if a.loc[s, 'Calmar'] > b.loc[s, 'Calmar'] else '−' for s in ('2016–20', '2021–24')))
        J[k] = dict(ok=dc['2016–20'] >= 0.15 and dc['2021–24'] >= 0.15 and pv >= 0.8 and ddd >= 0, nl=dc['2016–20'] >= 0 and dc['2021–24'] >= 0, d05=dc['2005–15'])
        L.append(f"| {k} | {dc['2005–15']:+.2f} | {dc['2016–20']:+.2f} | {dc['2021–24']:+.2f} | {dc['2016–24']:+.2f} | {pv:.2f} | {ddd*100:+.1f}pt | {' '.join(sd)} | {'過' if J[k]['ok'] else '不過'} |")
    mk = 'm=0.2 R20（主）'; pl = J['m=0.2 R10']['nl'] and J['m=0.2 R40']['nl']; veto = all(j['d05'] < 0 for j in J.values())
    res_ = '否決（L-104）' if veto else ('通過（待保留集與獨立複核）' if J[mk]['ok'] and pl else ('主版本過但高原脆弱' if J[mk]['ok'] else '不通過'))
    L.append(f'\n判定：{res_}（高原 R10、R40 不低於 X：{"是" if pl else "否"}）\n')
    L.append('\n## 交易統計\n'); L.append('| 版本 | 出場次數／年 | 平均減碼天數 | 平均曝險 |'); L.append('|---|---|---|---|')
    for k, s in ST.items(): L.append(f"| {k} | {s['f']:.2f} | {s['days']:.1f} | {s['exp']:.0%} |")
    f = lambda s, w: (1 + s.loc[w].iloc[1:]).prod() - 1
    PM = {k: E.path_mean(v) for k, v in V.items()}; idx = XP[0].index
    L.append('\n## X 最大 6 段回撤：同期各版本報酬（路徑平均）與主版本每條路徑平均出場次數\n')
    L.append('| 前高 → 谷底 | X | ' + ' | '.join(V) + ' | 主版本出場次數 |'); L.append('|' + '---|' * (len(V) + 3))
    for ep in sorted(M263.episodes(xm.loc[:END]), key=lambda e: e['depth'])[:6]:
        w = slice(ep['peak'], ep['trough']); a, b = idx.get_loc(ep['peak']), idx.get_loc(ep['trough'])
        nx = np.mean([sum(a <= x['t'] <= b for x in es) for _, _, es in EV[mk]])
        L.append(f"| {ep['peak']:%Y-%m-%d} → {ep['trough']:%Y-%m-%d} | {ep['depth']:.1%} | " + ' | '.join(f'{f(PM[k], w):+.1%}' for k in V) + f' | {nx:.1f} |')
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = pd.DataFrame({'X': yr(xm), **{k: yr(PM[k]) for k in V}})
    L.append('\n## 年度報酬（路徑平均）\n'); L.append('| 年 | ' + ' | '.join(Y.columns) + ' |'); L.append('|' + '---|' * (len(Y.columns) + 1))
    for y_, r in Y.iterrows(): L.append(f'| {y_} | ' + ' | '.join(f'{x:+.1%}' for x in r) + ' |')
    rv = rank.RankSim(engine.load_spec('v41'), B); mix = rank.MixSim(engine.load_spec('small_combo'), B); VP, BM = [], []
    for sb in SEEDS:
        VP += [p.loc[:END] for p in rv.run(NP, seed_base=sb, end=S.TEND)['paths']]; BM += [p.loc[:END] for p in mix.run(NP, seed_base=sb, end=S.TEND)['paths']]
    tb = seg(BM, trp); tc = seg([rank.mix_series([a, b], [0.6, 0.4]) for a, b in zip(V[mk], VP)], trp)
    L.append(f"\n- 參考（不計判定）：主版本 60%＋V4.1 40% Calmar {tc.loc['2005–15','Calmar']:.2f}／{tc.loc['2016–20','Calmar']:.2f}／{tc.loc['2021–24','Calmar']:.2f}，新基準 {tb.loc['2005–15','Calmar']:.2f}／{tb.loc['2016–20','Calmar']:.2f}／{tb.loc['2021–24','Calmar']:.2f}。")
    t = T[mk]
    head = f"{res_}（主版本 Calmar {t.loc['2005–15','Calmar']:.2f}／{t.loc['2016–20','Calmar']:.2f}／{t.loc['2021–24','Calmar']:.2f} vs X {tx.loc['2005–15','Calmar']:.2f}／{tx.loc['2016–20','Calmar']:.2f}／{tx.loc['2021–24','Calmar']:.2f}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={'X 管理 R20': PM[mk], 'X': xm}, n_variants=5)


if __name__ == '__main__':
    print(main()['summary'])
