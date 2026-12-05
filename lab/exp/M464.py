# M-464：EMA12／200 交叉＋放寬式移動停損（TradingView Traling.SL.Target）在 TX 上（登記見 registry_M.md M-464）
# 共用 M-463 的資料載入、連續合約與成交模擬（t 日收盤訊號 → t+1 開盤成交、微台指成本）。
import sys
from pathlib import Path
import numpy as np, pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'exp'))
import M463 as B

SEGS = B.SEGS
MAIN = dict(fast=12, slow=200, sl=0.05)
NEIGH = [dict(MAIN, fast=8), dict(MAIN, fast=20), dict(MAIN, slow=120), dict(MAIN, slow=250), dict(MAIN, sl=0.03), dict(MAIN, sl=0.08)]
TGT, STEP, TRAIL = 0.20, 0.005, 0.003


def rules(c, fast, slow, sl, allow=(1, -1)):
    """回傳：目標部位（t 日收盤決定）、交易清單。c＝加權指數收盤 Series。"""
    ef = c.ewm(span=fast, adjust=False).mean().to_numpy(); es = c.ewm(span=slow, adjust=False).mean().to_numpy()
    x = c.to_numpy(); n = len(x); pos = np.zeros(n); p = 0; trades = []
    ref = stop = tgt = np.nan; ent = -1
    for i in range(1, n):
        exited = False
        if p != 0:
            if p > 0 and x[i] >= ref * (1 + STEP):
                tgt *= 1 + TRAIL; stop *= 1 + TRAIL; ref *= 1 + STEP
            elif p < 0 and x[i] <= ref * (1 - STEP):
                tgt *= 1 - TRAIL; stop *= 1 - TRAIL; ref *= 1 - STEP
            why = None
            if p > 0: why = 'SL' if x[i] <= stop else ('目標' if x[i] >= tgt else None)
            else: why = 'SL' if x[i] >= stop else ('目標' if x[i] <= tgt else None)
            if why:
                trades.append(dict(side=p, sig=ent, exit_sig=i, why=why)); p = 0; exited = True
        if p == 0 and not exited and i >= slow:
            up = ef[i] > es[i] and ef[i - 1] <= es[i - 1]; dn = ef[i] < es[i] and ef[i - 1] >= es[i - 1]
            if up and 1 in allow: p = 1
            elif dn and -1 in allow: p = -1
            if p != 0:
                ref = x[i]; ent = i
                stop = x[i] * (1 - sl * p); tgt = x[i] * (1 + TGT * p)
        pos[i] = p
    if p != 0: trades.append(dict(side=p, sig=ent, exit_sig=n - 1, why='期末'))
    return pd.Series(pos, index=c.index), trades


def trade_stats(trades, r, idx, a, b):
    """逐筆淨報酬（用模擬日報酬在持有區間連乘）；只算訊號日落在區段內的交易。"""
    out = []
    for t in trades:
        s, e = idx[t['sig']], idx[t['exit_sig']]
        if not (pd.Timestamp(a) <= s <= pd.Timestamp(b)): continue
        rr = r.loc[s:e].iloc[1:]                   # 成交在訊號隔日
        if len(rr) and e < r.index[-1]: rr = pd.concat([rr, r.loc[e:].iloc[1:2]])  # 出場日隔日開盤平倉那根
        out.append(dict(side=t['side'], ret=(1 + rr).prod() - 1, days=len(rr), why=t['why']))
    return pd.DataFrame(out)


def main():
    f, exp, ix, tr = B.load(); cf = B.continuous(f, exp)
    c = ix.close                                   # 全歷史指數（1999 起）供 EMA 暖機
    L = ['# M-464：EMA 交叉＋放寬式移動停損（TX 連續合約；t 日收盤訊號、t+1 開盤成交；微台指成本；截至 2024-11-24）\n']

    base = {'一直做多': pd.Series(1.0, index=c.index)}
    m200 = c.rolling(200).mean(); base['B3 200 日線多空'] = pd.Series(np.where(m200.isna(), 0.0, np.where(c >= m200, 1.0, -1.0)), index=c.index)
    R = {k: B.simulate(s, cf)[0] for k, s in base.items()}
    SIG = {}; TR = {}
    for tag, cfg, allow in [('主版 12／200／5%', MAIN, (1, -1)), ('主版只做多', MAIN, (1,)), ('主版只做空', MAIN, (-1,))] + \
            [(f'鄰居 {k}={v}', cfg, (1, -1)) for cfg in NEIGH for k, v in cfg.items() if v != MAIN[k]]:
        s, t = rules(c, cfg['fast'], cfg['slow'], cfg['sl'], allow)
        SIG[tag] = s; TR[tag] = t; R[tag] = B.simulate(s, cf)[0]

    L.append('## 1. 績效（扣成本、1 倍名目）\n')
    L.append('| 版本 | ' + ' | '.join(f'{k} 年化／回撤／Calmar' for k in SEGS) + ' |\n|' + '---|' * (1 + len(SEGS)))
    for k, r in R.items():
        L.append(f'| {k} | ' + ' | '.join('{ann:+.1%}／{mdd:.1%}／{cal:.2f}'.format(**B.met(r.loc[a:b])) for a, b in SEGS.values()) + ' |')

    L.append('\n## 2. 交易統計（訊號日在區段內）\n')
    L.append('| 版本 | 區段 | 筆數 | 勝率 | 每筆淨報酬平均／中位數 | 平均持有日 | 多單筆數／平均 | 空單筆數／平均 | 出場：停損／目標／期末 |\n|---|---|---|---|---|---|---|---|---|')
    idx = c.index
    for k in ['主版 12／200／5%', '主版只做多', '主版只做空']:
        for seg, (a, b) in list(SEGS.items())[:2]:
            d = trade_stats(TR[k], R[k], idx, a, b)
            if d.empty: L.append(f'| {k} | {seg} | 0 | | | | | | |'); continue
            lo, sh = d[d.side > 0], d[d.side < 0]
            L.append(f'| {k} | {seg} | {len(d)} | {(d.ret > 0).mean():.0%} | {d.ret.mean():+.1%}／{d.ret.median():+.1%} | {d.days.mean():.0f} | '
                     f'{len(lo)}／{lo.ret.mean() if len(lo) else np.nan:+.1%} | {len(sh)}／{sh.ret.mean() if len(sh) else np.nan:+.1%} | '
                     f'{(d.why == "SL").sum()}／{(d.why == "目標").sum()}／{(d.why == "期末").sum()} |')
    d = trade_stats(TR['主版 12／200／5%'], R['主版 12／200／5%'], idx, '2007-01-01', '2024-11-24')
    L.append('\n主版逐筆（訊號日、方向、淨報酬、持有日、出場原因）：' + '；'.join(
        f'{idx[t["sig"]].date()} {"多" if t["side"] > 0 else "空"} {x.ret:+.1%} {x.days}日 {x.why}'
        for t, (_, x) in zip([t for t in TR['主版 12／200／5%'] if pd.Timestamp('2007-01-01') <= idx[t['sig']] <= pd.Timestamp('2024-11-24')], d.iterrows())))

    L.append('\n## 3. 判準\n')
    rng = np.random.default_rng(464); res = {}
    L.append('| 區段 | 主版 Calmar | 一直做多 | 差 | ①≥+0.15 | 隨機 Calmar 中位數［5%，95%］ | 百分位 | ②≥80 |\n|---|---|---|---|---|---|---|---|')
    for seg, (a, b) in list(SEGS.items())[:2]:
        mc = B.met(R['主版 12／200／5%'].loc[a:b])['cal']; bc = B.met(R['一直做多'].loc[a:b])['cal']
        sig = SIG['主版 12／200／5%'].loc[a:b]; sg = B.segs_of(sig); C = []
        for _ in range(1000):
            o = rng.permutation(len(sg)); v = np.concatenate([np.full(sg[i][1], sg[i][0]) for i in o])
            C.append(B.met(B.simulate(pd.Series(v, index=sig.index), cf.loc[a:b])[0])['cal'])
        C = np.array(C); pc = (C < mc).mean() * 100
        res[seg] = (mc - bc >= 0.15, pc >= 80)
        L.append(f'| {seg} | {mc:.2f} | {bc:.2f} | {mc - bc:+.2f} | {"✓" if res[seg][0] else "✗"} | {np.median(C):.2f}［{np.percentile(C, 5):.2f}，{np.percentile(C, 95):.2f}］ | {pc:.0f} | {"✓" if res[seg][1] else "✗"} |')
    a, b = SEGS['確認 2016–24/11']; bc = B.met(R['一直做多'].loc[a:b])['cal']
    nb = [k for k in R if k.startswith('鄰居')]; ok3 = sum(B.met(R[k].loc[a:b])['cal'] >= bc for k in nb)
    L.append(f'\n③ 鄰居確認段 Calmar ≥ 一直做多（{bc:.2f}）：{ok3}／{len(nb)}（門檻 5）')
    passed = all(x for v in res.values() for x in v) and ok3 >= 5
    L.append(f'\n**判定：{"通過，提名登記 L" if passed else "不通過"}**')

    ext = {}
    for key, name, lab in (('M294', 'x_dh5_det', 'X1 主候選'), ('L163', 'merge_A', '定版合併版')):
        z = np.load(LAB / 'results' / key / 'series.npz', allow_pickle=True)
        i = list(map(str, z['names'])).index(name); dd = pd.DatetimeIndex(z['dates'].astype('datetime64[D]'))
        v = z['values']; v = v[:, i] if v.ndim == 2 and v.shape[0] == len(dd) else v[i]; ext[lab] = pd.Series(v, index=dd)
    L.append('\n## 4. 與既有策略的相關（2007-01～2024-11-24，日／月）\n')
    for k in ['主版 12／200／5%', '主版只做多', '主版只做空']:
        cells = []
        for lab, s in ext.items():
            x = R[k].loc['2007-01-01':'2024-11-24']; y = s.reindex(x.index); ok = y.notna()
            xm = (1 + x[ok]).groupby(x[ok].index.to_period('M')).prod() - 1; ym = (1 + y[ok]).groupby(y[ok].index.to_period('M')).prod() - 1
            cells.append(f'{lab} {np.corrcoef(x[ok], y[ok])[0, 1]:.2f}／{np.corrcoef(xm, ym)[0, 1]:.2f}')
        L.append(f'- {k}：' + '；'.join(cells))

    L.append('\n## 5. 逐年報酬（扣成本）\n')
    ks = ['一直做多', '主版 12／200／5%', '主版只做多', '主版只做空']
    L.append('| 年 | ' + ' | '.join(ks) + ' |\n|' + '---|' * (1 + len(ks)))
    for y in range(2007, 2025):
        L.append(f'| {y} | ' + ' | '.join(f'{(1 + R[k].loc[str(y)]).prod() - 1:+.1%}' for k in ks) + ' |')

    m = lambda k, s: B.met(R[k].loc[s[0]:s[1]])['cal']
    head = (f'{"通過" if passed else "不通過"}；主版 Calmar 探索/確認 {m("主版 12／200／5%", SEGS["探索 2007–15"]):.2f}/{m("主版 12／200／5%", SEGS["確認 2016–24/11"]):.2f}'
            f'（一直做多 {m("一直做多", SEGS["探索 2007–15"]):.2f}/{m("一直做多", SEGS["確認 2016–24/11"]):.2f}）；鄰居 {ok3}/6')
    return dict(summary='\n'.join(L), headline=head, series={k: R[k].loc['2007-01-01':] for k in R}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
