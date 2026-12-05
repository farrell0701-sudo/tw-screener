# M-465：SMA14／28 交叉＋分段停損（TradingView Stepped trailing strategy example）在 TX 上（登記見 registry_M.md M-465）
import sys
from pathlib import Path
import numpy as np, pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'exp'))
import M463 as B

SEGS = B.SEGS
MAIN = dict(fast=14, slow=28, k=1.0, trail=False)
VERS = {'主版 14／28 預設': MAIN, '移動版（階段3起移動停損）': dict(MAIN, trail=True),
        '鄰居 均線10／20': dict(MAIN, fast=10, slow=20), '鄰居 均線20／40': dict(MAIN, fast=20, slow=40),
        '鄰居 比例×0.6': dict(MAIN, k=0.6), '鄰居 比例×1.6': dict(MAIN, k=1.6)}
SL, TP1, TP2, TP3 = 0.05, 0.05, 0.10, 0.15


def rules(ix, fast, slow, k, trail):
    o, h, c = ix.open.to_numpy(), ix['max'].to_numpy(), ix.close.to_numpy()
    sf = ix.close.rolling(fast).mean().to_numpy(); ss = ix.close.rolling(slow).mean().to_numpy()
    sl, t1, t2, t3 = SL * k, TP1 * k, TP2 * k, TP3 * k
    n = len(c); pos = np.zeros(n); p = 0; trades = []
    pend = False; E = stop = tgt = hh = np.nan; stage = 0; sig = -1
    for i in range(1, n):
        exited = False
        if pend:                                     # 今天開盤成交：設定進場價與階段 1
            E = o[i]; stage = 1; stop = E * (1 - sl); tgt = E * (1 + t3); hh = h[i]; pend = False
            entry_i = i
        if p == 1 and stage >= 1:
            why = None
            if c[i] <= stop: why = '停損' if stop < E * 0.999 else ('保本' if stop < E * 1.001 else '鎖利')
            elif not np.isnan(tgt) and c[i] >= tgt: why = '停利'
            if why:
                trades.append(dict(sig=sig, exit_sig=i, why=why)); p = 0; stage = 0; exited = True
            else:
                hh = max(hh, h[i])
                if stage == 1 and h[i] >= E * (1 + t1): stage = 2; stop = E
                elif stage == 2 and h[i] >= E * (1 + t2):
                    stage = 3; stop = E * (1 + t1)
                    if trail: tgt = np.nan
                if stage == 3 and trail and hh >= E * (1 + t3): stop = max(stop, hh - (t3 - t2) * E)
        if p == 0 and not exited and i >= slow and sf[i] > ss[i] and sf[i - 1] <= ss[i - 1]:
            p = 1; pend = True; sig = i
        pos[i] = p
    if p: trades.append(dict(sig=sig, exit_sig=n - 1, why='期末'))
    return pd.Series(pos, index=ix.index), trades


def cross_only(ix, fast, slow):
    sf = ix.close.rolling(fast).mean(); ss = ix.close.rolling(slow).mean()
    return pd.Series(np.where(sf.isna() | ss.isna(), 0.0, np.where(sf > ss, 1.0, 0.0)), index=ix.index)


def tv_style(sig, cf, a, b, capital=1e5, mult=200.0):
    """TradingView 口徑：固定 1 口大台、初始資金 10 萬，損益 = 點數 × 200 − 成本（微台成本按大台 20 元＋稅＋1 點）。"""
    tgt = sig.reindex(cf.index).ffill().fillna(0.0); new = tgt.shift(1).fillna(0.0); old = new.shift(1).fillna(0.0)
    cp, o, c = cf.cprev, cf.o.fillna(cf.cprev), cf.c.fillna(cf.o.fillna(cf.cprev))
    pts = old * (o - cp) + new * (c - o)
    cost = ((new - old).abs() + cf.roll_close.astype(float) * new.abs() * 2) * (20 + mult * 1 + cp * mult * 2e-5)
    pnl = (pts * mult - cost).loc[a:b]
    eq = capital + pnl.cumsum()
    return pnl.sum() / capital, (eq - eq.cummax()).min() / capital, (eq <= 0).any()


def main():
    f, exp, ix, tr = B.load(); cf = B.continuous(f, exp)
    L = ['# M-465：SMA 交叉＋分段停損（TX 連續合約；t 日收盤訊號、t+1 開盤成交；微台指成本；截至 2024-11-24）\n']
    R = {'一直做多': B.simulate(pd.Series(1.0, index=ix.index), cf)[0]}; SIG = {}; TR = {}
    for k, cfg in VERS.items():
        s, t = rules(ix, **cfg); SIG[k] = s; TR[k] = t; R[k] = B.simulate(s, cf)[0]
    R['對照：14／28 交叉進出（無分段停損）'] = B.simulate(cross_only(ix, 14, 28), cf)[0]

    L.append('## 1. 績效（扣成本、1 倍名目）\n')
    L.append('| 版本 | ' + ' | '.join(f'{k} 年化／回撤／Calmar' for k in SEGS) + ' |\n|' + '---|' * (1 + len(SEGS)))
    for k, r in R.items():
        L.append(f'| {k} | ' + ' | '.join('{ann:+.1%}／{mdd:.1%}／{cal:.2f}'.format(**B.met(r.loc[a:b])) for a, b in SEGS.values()) + ' |')

    L.append('\n## 2. 交易統計（訊號日在區段內）\n')
    L.append('| 版本 | 區段 | 筆數 | 每年筆數 | 勝率 | 每筆淨報酬平均／中位數 | 平均持有日 | 出場：停損／保本／鎖利／停利／期末 |\n|---|---|---|---|---|---|---|---|')
    idx = ix.index
    for k in ['主版 14／28 預設', '移動版（階段3起移動停損）']:
        for seg, (a, b) in list(SEGS.items())[:2]:
            rows = []
            for t in TR[k]:
                s, e = idx[t['sig']], idx[t['exit_sig']]
                if not (pd.Timestamp(a) <= s <= pd.Timestamp(b)): continue
                rr = R[k].loc[s:e].iloc[1:]
                nxt = R[k].loc[e:].iloc[1:2]
                rr = pd.concat([rr, nxt])
                rows.append(dict(ret=(1 + rr).prod() - 1, days=len(rr), why=t['why']))
            d = pd.DataFrame(rows); yrs = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25
            w = d.why.value_counts()
            L.append(f'| {k} | {seg} | {len(d)} | {len(d) / yrs:.1f} | {(d.ret > 0).mean():.0%} | {d.ret.mean():+.2%}／{d.ret.median():+.2%} | {d.days.mean():.0f} | '
                     + '／'.join(str(int(w.get(x, 0))) for x in ('停損', '保本', '鎖利', '停利', '期末')) + ' |')

    L.append('\n## 3. 判準\n')
    rng = np.random.default_rng(465)
    bc = {seg: B.met(R['一直做多'].loc[a:b])['cal'] for seg, (a, b) in SEGS.items()}
    cand = {}
    for k in ['主版 14／28 預設', '移動版（階段3起移動停損）']:
        cand[k] = [B.met(R[k].loc[a:b])['cal'] for a, b in list(SEGS.values())[:2]]
    best = max(cand, key=lambda k: min(cand[k][0] - bc['探索 2007–15'], cand[k][1] - bc['確認 2016–24/11']))
    L.append(f'較好者：{best}（Calmar 探索 {cand[best][0]:.2f}／確認 {cand[best][1]:.2f}；一直做多 {bc["探索 2007–15"]:.2f}／{bc["確認 2016–24/11"]:.2f}）\n')
    L.append('| 區段 | Calmar | 一直做多 | 差 | ①≥+0.15 | 隨機中位數［5%，95%］ | 百分位 | ②≥80 |\n|---|---|---|---|---|---|---|---|')
    res = []
    for seg, (a, b) in list(SEGS.items())[:2]:
        mc = B.met(R[best].loc[a:b])['cal']; sg = B.segs_of(SIG[best].loc[a:b]); C = []
        for _ in range(1000):
            o = rng.permutation(len(sg)); v = np.concatenate([np.full(sg[i][1], sg[i][0]) for i in o])
            C.append(B.met(B.simulate(pd.Series(v, index=SIG[best].loc[a:b].index), cf.loc[a:b])[0])['cal'])
        C = np.array(C); pc = (C < mc).mean() * 100; res += [mc - bc[seg] >= 0.15, pc >= 80]
        L.append(f'| {seg} | {mc:.2f} | {bc[seg]:.2f} | {mc - bc[seg]:+.2f} | {"✓" if mc - bc[seg] >= 0.15 else "✗"} | {np.median(C):.2f}［{np.percentile(C, 5):.2f}，{np.percentile(C, 95):.2f}］ | {pc:.0f} | {"✓" if pc >= 80 else "✗"} |')
    a, b = SEGS['確認 2016–24/11']
    nb = [k for k in VERS if k.startswith('鄰居')]; ok3 = sum(B.met(R[k].loc[a:b])['cal'] >= bc['確認 2016–24/11'] for k in nb)
    L.append(f'\n③ 鄰居確認段 Calmar ≥ 一直做多：{ok3}／{len(nb)}（門檻 3）')
    passed = all(res) and ok3 >= 3
    L.append(f'\n**判定：{"通過，提名登記 L" if passed else "不通過"}**')

    L.append('\n## 4. TradingView 口徑（2012-01-01～2024-11-22；固定 1 口大台；初始資金 10 萬；扣成本）\n')
    L.append('| 版本 | 總報酬率 | 最大回撤（占初始資金） | 權益曾 ≤ 0 |\n|---|---|---|---|')
    for k, s in [('買進持有', pd.Series(1.0, index=ix.index)), ('主版 14／28 預設', SIG['主版 14／28 預設']), ('移動版', SIG['移動版（階段3起移動停損）'])]:
        tot, dd, neg = tv_style(s, cf, '2012-01-01', '2024-11-22')
        L.append(f'| {k} | {tot:+,.0%} | {dd:.0%} | {"是" if neg else "否"} |')

    ext = {}
    for key, name, lab in (('M294', 'x_dh5_det', 'X1 主候選'), ('L163', 'merge_A', '定版合併版')):
        z = np.load(LAB / 'results' / key / 'series.npz', allow_pickle=True)
        i = list(map(str, z['names'])).index(name); dd = pd.DatetimeIndex(z['dates'].astype('datetime64[D]'))
        v = z['values']; v = v[:, i] if v.ndim == 2 and v.shape[0] == len(dd) else v[i]; ext[lab] = pd.Series(v, index=dd)
    L.append('\n## 5. 與既有策略的相關（2007-01～2024-11-24，日／月）\n')
    for k in ['主版 14／28 預設', '移動版（階段3起移動停損）']:
        cells = []
        for lab, s in ext.items():
            x = R[k].loc['2007-01-01':'2024-11-24']; y = s.reindex(x.index); ok = y.notna()
            xm = (1 + x[ok]).groupby(x[ok].index.to_period('M')).prod() - 1; ym = (1 + y[ok]).groupby(y[ok].index.to_period('M')).prod() - 1
            cells.append(f'{lab} {np.corrcoef(x[ok], y[ok])[0, 1]:.2f}／{np.corrcoef(xm, ym)[0, 1]:.2f}')
        L.append(f'- {k}：' + '；'.join(cells))

    L.append('\n## 6. 逐年報酬（扣成本）\n')
    ks = ['一直做多', '主版 14／28 預設', '移動版（階段3起移動停損）', '對照：14／28 交叉進出（無分段停損）']
    L.append('| 年 | ' + ' | '.join(ks) + ' |\n|' + '---|' * (1 + len(ks)))
    for y in range(2007, 2025):
        L.append(f'| {y} | ' + ' | '.join(f'{(1 + R[k].loc[str(y)]).prod() - 1:+.1%}' for k in ks) + ' |')

    m = lambda k, s: B.met(R[k].loc[s[0]:s[1]])['cal']
    head = (f'{"通過" if passed else "不通過"}；主版 Calmar 探索/確認 {m("主版 14／28 預設", SEGS["探索 2007–15"]):.2f}/{m("主版 14／28 預設", SEGS["確認 2016–24/11"]):.2f}，'
            f'移動版 {m("移動版（階段3起移動停損）", SEGS["探索 2007–15"]):.2f}/{m("移動版（階段3起移動停損）", SEGS["確認 2016–24/11"]):.2f}（一直做多 {bc["探索 2007–15"]:.2f}/{bc["確認 2016–24/11"]:.2f}）')
    return dict(summary='\n'.join(L), headline=head, series={k: R[k].loc['2007-01-01':] for k in R}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
