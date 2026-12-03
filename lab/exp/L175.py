# L-175：X 組合層回撤控制（跌 3% 後 5 日仍 ≤ −4% → 曝險 m；X 池等權指數 RSI14 < 門檻或影子淨值回到前高 −2% 內 → 恢復）。6 個變體。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank, evalu as E
import L171, M263, M266
from L165 import SEEDS, NP, END, SEGS, seg

TRIG, K, LVL, BACK = 0.03, 5, 0.04, 0.02
C_OUT, C_IN = 0.00535, 0.00235


def rsi(x, n=14):
    d = x.diff(); up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def overlay(r, R, m, th):
    """r：X 路徑日報酬；R：X 池 RSI（同索引 ndarray）。回傳管理後報酬與統計。"""
    x = r.values; n = len(x); eq = np.cumprod(1 + x); out = np.zeros(n); e = np.ones(n)
    pk = 1.0; crossed = False; s = -1; used = False; state = 1.0; pend = {}  # pend：日 → 新曝險
    ev = []; cur = None
    for i in range(n):
        if i in pend:
            new = pend.pop(i)
            if new != state:
                cost = (C_OUT if new < state else C_IN) * abs(state - new)
                out_i_cost = cost
            else: out_i_cost = 0.0
            state = new
        else: out_i_cost = 0.0
        e[i] = state; out[i] = state * x[i] - out_i_cost
        if eq[i] > pk:                                          # 新高 → 重設
            pk = eq[i]; crossed = False; used = False; s = -1
            continue
        dd = eq[i] / pk - 1
        if not crossed and dd <= -TRIG: crossed = True; s = i
        if crossed and not used and state == 1.0 and i == s + K and dd <= -LVL and not any(v < 1 for v in pend.values()):
            pend[i + 2] = m; used = True; cur = dict(t=i, out=i + 2); ev.append(cur)
        if state < 1.0 and cur is not None and 'back' not in cur and i >= cur['out']:
            if np.isfinite(R[i]) and R[i] < th: pend[i + 2] = 1.0; cur['back'] = i + 2; cur['how'] = 'RSI'
            elif dd >= -BACK: pend[i + 2] = 1.0; cur['back'] = i + 2; cur['how'] = '備援'
    return pd.Series(out, index=r.index), e, ev


def main():
    B = Base(); S = L171.XFix(B); d = pd.DatetimeIndex(B.dates)
    trp = pd.Series(B.get('TAIEX_TR_RET'), index=d).loc[:END]
    XP = [S.path(p, ('all', 10, 1.0), 'E1', sb)[0] for sb in SEEDS for p in range(NP)]
    Rr = M266.daily_returns(B); mem = np.zeros(Rr.shape, bool)
    for (t, c, i0, i1) in M266.cohorts(S): mem[i0 + 1:i1 + 1, c] = True
    with np.errstate(all='ignore'): pr = np.nanmean(np.where(mem, Rr, np.nan), 1)
    pidx = pd.Series(np.nan_to_num(pr), index=d); RS = rsi((1 + pidx).cumprod()).reindex(XP[0].index).values
    V = {}; ST = {}
    for m in (0.2, 0.0):
        for th in (40, 35, 30):
            k = f'm={m:g} RSI{th}'; res = [overlay(p, RS, m, th) for p in XP]
            V[k] = [a for a, _, _ in res]; ev = [x for _, _, e in res for x in e]; yrs = len(XP[0]) / 252
            nb = [x for x in ev if 'back' in x]
            ST[k] = dict(出場次數每年=len(ev) / len(XP) / yrs, 平均減碼天數=np.mean([x['back'] - x['out'] for x in nb]) if nb else np.nan,
                         平均曝險=np.mean([e.mean() for _, e, _ in res]), RSI再進場比例=np.mean([x['how'] == 'RSI' for x in nb]) if nb else np.nan,
                         三日內再進場=np.mean([x['back'] - x['out'] <= 3 for x in nb]) if nb else np.nan)
    tx = seg(XP, trp); xm = E.path_mean(XP)
    T = {'X 單獨（E1）': tx}
    for k, v in V.items(): T[k] = seg(v, trp)
    L = ['# L-175：X 組合層回撤控制（3 組種子 × 100 路徑中位數；到 2024-12-31）\n']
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
        J[k] = dict(ok=dc['2016–20'] >= 0.15 and dc['2021–24'] >= 0.15 and pv >= 0.8 and ddd >= 0, nl=dc['2016–20'] >= 0 and dc['2021–24'] >= 0)
        L.append(f"| {k} | {dc['2005–15']:+.2f} | {dc['2016–20']:+.2f} | {dc['2021–24']:+.2f} | {dc['2016–24']:+.2f} | {pv:.2f} | {ddd*100:+.1f}pt | {' '.join(sd)} | {'過' if J[k]['ok'] else '不過'} |")
    res_txt = []
    for m in ('0.2', '0'):
        main_ = J[f'm={m} RSI35']['ok']; pl = J[f'm={m} RSI40']['nl'] and J[f'm={m} RSI30']['nl']
        res_txt.append(f"m={m}：{'通過（待保留集與獨立複核）' if main_ and pl else ('主版本過但高原脆弱' if main_ else '不通過')}")
    L.append('\n判定：' + '；'.join(res_txt) + '（主＝m=0.2 RSI35；高原＝同 m 的 RSI40、30 不低於 X）\n')
    L.append('\n## 交易統計\n'); L.append('| 版本 | 出場次數／年 | 平均減碼天數 | 平均曝險 | RSI 再進場比例 | 3 日內再進場 |'); L.append('|---|---|---|---|---|---|')
    for k, s in ST.items(): L.append(f"| {k} | {s['出場次數每年']:.2f} | {s['平均減碼天數']:.1f} | {s['平均曝險']:.0%} | {s['RSI再進場比例']:.0%} | {s['三日內再進場']:.0%} |")
    f = lambda s, w: (1 + s.loc[w].iloc[1:]).prod() - 1
    PM = {k: E.path_mean(v) for k, v in V.items()}
    L.append('\n## X 最大 6 段回撤：同期各版本報酬（路徑平均）\n'); L.append('| 前高 → 谷底 | X | ' + ' | '.join(V) + ' |'); L.append('|' + '---|' * (len(V) + 2))
    for e in sorted(M263.episodes(xm.loc[:END]), key=lambda e: e['depth'])[:6]:
        w = slice(e['peak'], e['trough'])
        L.append(f"| {e['peak']:%Y-%m-%d} → {e['trough']:%Y-%m-%d} | {e['depth']:.1%} | " + ' | '.join(f'{f(PM[k], w):+.1%}' for k in V) + ' |')
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = pd.DataFrame({'X': yr(xm), **{k: yr(PM[k]) for k in ('m=0.2 RSI35', 'm=0 RSI35', 'm=0.2 RSI30')}})
    L.append('\n## 年度報酬（路徑平均）\n'); L.append('| 年 | ' + ' | '.join(Y.columns) + ' |'); L.append('|' + '---|' * (len(Y.columns) + 1))
    for y_, r in Y.iterrows(): L.append(f'| {y_} | ' + ' | '.join(f'{x:+.1%}' for x in r) + ' |')
    # 參考：與 V4.1 60/40 合併 vs 新基準
    rv = rank.RankSim(engine.load_spec('v41'), B); mix = rank.MixSim(engine.load_spec('small_combo'), B); VP, BM = [], []
    for sb in SEEDS:
        VP += [p.loc[:END] for p in rv.run(NP, seed_base=sb, end=S.TEND)['paths']]; BM += [p.loc[:END] for p in mix.run(NP, seed_base=sb, end=S.TEND)['paths']]
    tb = seg(BM, trp); tc = seg([rank.mix_series([a, b], [0.6, 0.4]) for a, b in zip(V['m=0.2 RSI35'], VP)], trp)
    L.append(f"\n- 參考（不計判定）：主版本 60%＋V4.1 40% Calmar {tc.loc['2005–15','Calmar']:.2f}／{tc.loc['2016–20','Calmar']:.2f}／{tc.loc['2021–24','Calmar']:.2f}，新基準 {tb.loc['2005–15','Calmar']:.2f}／{tb.loc['2016–20','Calmar']:.2f}／{tb.loc['2021–24','Calmar']:.2f}。")
    t = T['m=0.2 RSI35']
    head = f"{'；'.join(res_txt)}（主版本 Calmar {t.loc['2005–15','Calmar']:.2f}／{t.loc['2016–20','Calmar']:.2f}／{t.loc['2021–24','Calmar']:.2f} vs X {tx.loc['2005–15','Calmar']:.2f}／{tx.loc['2016–20','Calmar']:.2f}／{tx.loc['2021–24','Calmar']:.2f}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={'X 管理 m0.2 RSI35': PM['m=0.2 RSI35'], 'X': xm}, n_variants=6)


if __name__ == '__main__':
    print(main()['summary'])
