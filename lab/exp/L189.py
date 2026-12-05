# L-189：X 主候選＋20% 台指期空單（多空點系列：V0 基準、V1 均線緩衝、V2 週 RSI 停利、V3 再進場、V4 週 W%R 版）。判準見 registry_L.md L-189。
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from L155 import bull_line

START, END = pd.Timestamp('2005-01-01'), pd.Timestamp('2024-11-24'); COST = 0.0005; W = 0.2
SEEDS, NP = (1000, 2000, 3000), 100
SEGS = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24/11': ('2021-01-01', '2024-11-24'), '全期': ('2005-01-01', '2024-11-24')}
DEEP = {'2008': ('2008-05-21', '2008-10-28'), '2015': ('2015-07-03', '2015-08-24'), '2020': ('2020-01-20', '2020-03-23'),
        '2022': ('2021-12-30', '2022-10-25'), '2024-07': ('2024-07-11', '2024-08-06')}


def ma_state(tr):
    up = pd.concat([(tr.rolling(n).mean().diff() > 0) for n in (10, 20, 60)], axis=1)
    dn = pd.concat([(tr.rolling(n).mean().diff() < 0) for n in (10, 20, 60)], axis=1)
    allD = dn.all(axis=1).to_numpy(); mixed = ~(up.all(axis=1) | dn.all(axis=1)).to_numpy()
    st = np.zeros(len(tr), bool); cur = False; rd = rm = 0          # True＝空頭狀態，False＝糾纏（含其他）
    for t in range(len(tr)):
        rd = rd + 1 if allD[t] else 0; rm = rm + 1 if mixed[t] else 0
        if rd >= 3: cur = True
        elif rm >= 3: cur = False
        st[t] = cur
    return st


def weekly(tr, d):
    wk = d.to_period('W-FRI'); c = tr.groupby(wk).last(); last_day = pd.Series(d, index=d).groupby(wk).max()
    dlt = c.diff(); up = dlt.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean(); dn = (-dlt.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + up / dn)
    hi = tr.groupby(wk).max().rolling(14).max(); lo = tr.groupby(wk).min().rolling(14).min(); wr = (hi - c) / (hi - lo) * -100
    to_daily = lambda s: pd.Series(s.values, index=pd.DatetimeIndex(last_day.values)).reindex(d).ffill()
    return to_daily(rsi).to_numpy(), to_daily(wr).to_numpy()


def positions(v, bear, mast, rsi, wr):
    osc, stop, reb = (rsi, 30, 40) if v != 4 else (wr, -80, -60)
    n = len(bear); pos = np.zeros(n); short = stopped = armed = False; ns = nr = 0
    for t in range(n):
        if not bear[t]: short = stopped = armed = False
        else:
            if short:
                if v >= 2 and osc[t] < stop: short = False; stopped = True; armed = False; ns += 1
            elif not stopped:
                if v == 0 or mast[t]: short = True
            elif v >= 3:
                if osc[t] >= reb: armed = True
                elif armed and osc[t] < reb: short = True; armed = False; nr += 1
        pos[t] = -1.0 if short else 0.0
    return pos, ns, nr


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); dd = d[(d >= START) & (d <= END)]
    tr = B.P['index']['TAIEX_TR'].reindex(d).ffill(); px = B.P['index']['TAIEX_P'].reindex(d).ffill(); trr = tr.pct_change()
    bear = bull_line(px.to_numpy(), d); mast = ma_state(tr); rsi, wr = weekly(tr, d)
    sim = full.FullSim(engine.load_spec('x_dh5'), B)
    XP = {sb: [p.reindex(dd).fillna(0.0) for p in sim.run(NP, seed_base=sb, end=str(END.date()))['paths']] for sb in SEEDS}
    xmean = E.path_mean([p for sb in SEEDS for p in XP[sb]])

    def med(paths, lo, hi): return np.nanmedian([E.met(p.loc[lo:hi])[2] for p in paths])
    base = {sb: {k: med(XP[sb], *v) for k, v in SEGS.items()} for sb in SEEDS}
    L = [f'# L-189：X 主候選＋20% 台指期空單（{dd[0].date()}～{dd[-1].date()}；3 種子 × {NP} 路徑 Calmar 中位數；保險判準）\n',
         '| 變體 | 種子 | ' + ' | '.join(f'{k} Calmar（X）' for k in SEGS) + ' |', '|' + '---|' * (2 + len(SEGS))]
    res = {}; extra = []; srs = []
    for v in range(5):
        raw, ns, nr = positions(v, bear, mast, rsi, wr)
        pos = pd.Series(raw, index=d).shift(1).fillna(0.0)
        r = (pos * trr - pos.diff().abs().fillna(0) * COST).reindex(dd).fillna(0.0)
        ok1 = []; ok2 = []; diff05 = []
        for sb in SEEDS:
            ov = [p + W * r for p in XP[sb]]; c = {k: med(ov, *sv) for k, sv in SEGS.items()}
            L.append(f'| V{v} | {sb} | ' + ' | '.join(f'{c[k]:.2f}（{base[sb][k]:.2f}）' for k in SEGS) + ' |')
            diff05.append(c['2005–15'] - base[sb]['2005–15']); ok2.append(c['2016–20'] >= base[sb]['2016–20'] - 0.15 and c['2021–24/11'] >= base[sb]['2021–24/11'] - 0.15)
        P = E.boot_p(xmean + W * r, xmean, lo='2005-01-01', hi='2015-12-31', n=1000)
        c1 = min(diff05) >= 0.15 and P >= 0.8; c2 = all(ok2); c3 = all(x > 0 for x in diff05)
        res[v] = dict(pass_=c1 and c2 and c3, d05=np.median(diff05), P=P, c1=c1, c2=c2, c3=c3)
        srs.append(E.met(xmean + W * r)[3] / np.sqrt(252))
        on = pos.reindex(dd) != 0; grp = (on != on.shift()).cumsum()[on]
        segs = [(1 + r[g.index]).prod() - 1 for _, g in grp.groupby(grp)]
        deep = '／'.join(f'{(1 + r.loc[a:b].iloc[1:]).prod() - 1:+.0%}' for a, b in DEEP.values())
        st = E.met(r)
        extra.append(f'| V{v} | {on.mean():.0%} | {len(segs)}／{np.mean(np.array(segs) < 0):.0%} | {st[0]:+.1%}／{st[1]:.1%} | {deep} | {ns}／{nr} |')
    L += ['\n## 判準（保險判準）', '| 變體 | ① 05–15 差（中位數）／P | ② 2016 後兩段不差於 −0.15 | ③ 種子一致 | 通過 |', '|---|---|---|---|---|']
    for v, x in res.items():
        L.append(f"| V{v} | {x['d05']:+.2f}／{x['P']:.2f} {'✓' if x['c1'] else '✗'} | {'✓' if x['c2'] else '✗'} | {'✓' if x['c3'] else '✗'} | {'**通過**' if x['pass_'] else '不通過'} |")
    passed = [v for v, x in res.items() if x['pass_']]
    pick = None
    if passed:
        pick = passed[0]
        for v in passed[1:]:
            if res[v]['d05'] - res[pick]['d05'] >= 0.15: pick = v
    t = json.loads((LAB / 'registry' / 'trials.json').read_text(encoding='utf-8')); nglob = t['N0'] + sum(x['variants'] for x in t['log']) + 5
    lin = sum(x['variants'] for x in t['log'] if x['id'] in ('L-160', 'L-161', 'L-166')) + 5
    var = max(np.var(srs, ddof=1), 0.26 ** 2 / 252)          # M-296：試驗間年化 Sharpe SD 0.26
    if pick is not None:
        rr = xmean + W * positions_r(pick, bear, mast, rsi, wr, d, dd, trr)
        L.append(f'\n**採用 V{pick}**（通過者中最簡單，除非較複雜者 05–15 高 ≥ 0.15）。DSR：本線 N=5 {E.dsr(rr, 5, var):.3f}｜血緣 N={lin} {E.dsr(rr, lin, var):.3f}｜全域 N={nglob} {E.dsr(rr, nglob, var):.3f}')
    else:
        L.append('\n**全部不通過。**')
    L += ['\n## 描述', '| 變體 | 放空時間 | 空單段數／虧損比例 | 空單單獨 年化／回撤 | 深跌空單報酬（08／15／20／22／24-07） | 停利／再進場次數 |', '|---|---|---|---|---|---|'] + extra
    L.append('\n（空單 0.2 倍、保證金另放、未計現金利息；訊號一律前一日。）')
    head = f"L-189 保險判準：{'採用 V' + str(pick) if pick is not None else '全部不通過'}"
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=5)


def positions_r(v, bear, mast, rsi, wr, d, dd, trr):
    raw, _, _ = positions(v, bear, mast, rsi, wr); pos = pd.Series(raw, index=d).shift(1).fillna(0.0)
    return (pos * trr - pos.diff().abs().fillna(0) * COST).reindex(dd).fillna(0.0)


if __name__ == '__main__':
    print(main()['summary'])
