# M-298：品質股池（毛利率門檻＋連 8 季獲利）的大小、與 X 的重疊，以及股池等權組合的獨立表現（奇數代碼 2008–15）。描述性＋方向判斷。
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
from panel import twdata_path
import engine, full

END = '2026-11-13'; EXP = ('2008-01-01', '2015-12-31')
NAMES = {'營業收入': 'rev', '營業毛利(毛損)': 'gp', '本期淨利(淨損)': 'np', '營業利益(損失)': 'op', '營業淨利(淨損)': 'op'}


def load_fin():
    fs = [f for f in sorted(glob.glob(str(twdata_path() / 'derived' / 'financials' / '*.parquet'))) if int(Path(f).stem) >= 2005]
    d = pd.concat([pd.read_parquet(f, columns=['security_key', 'statement', 'period_end', 'origin_name', 'value', 'available_date']) for f in fs])
    d = d[(d.statement == 'income') & d.security_key.notna()].copy()
    d['origin_name'] = d.origin_name.astype(str).str.replace('（', '(').str.replace('）', ')')
    d = d[d.origin_name.isin(NAMES)]; d['k'] = d.origin_name.map(NAMES)
    p = d.pivot_table(index=['security_key', 'period_end'], columns='k', values='value', aggfunc='last').reset_index()
    av = d.groupby(['security_key', 'period_end']).available_date.max().reset_index(); p = p.merge(av, on=['security_key', 'period_end'])
    p['period_end'] = pd.to_datetime(p.period_end); p['available_date'] = pd.to_datetime(p.available_date)
    p = p.sort_values(['security_key', 'period_end']); g = p.groupby('security_key')
    for c in ('rev', 'gp', 'op'): p[c + '4'] = g[c].transform(lambda s: s.rolling(4, min_periods=4).sum())
    p['gm'] = p.gp4 / p.rev4; p['om'] = p.op4 / p.rev4
    p['np8'] = g['np'].transform(lambda s: (s > 0).astype(float).where(s.notna()).rolling(8, min_periods=8).sum())
    return p


def snapshot(p, t):
    q = p[p.available_date < t].groupby('security_key').tail(1)
    return q[q.period_end >= t - pd.Timedelta(days=200)].set_index('security_key')


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); keys = np.asarray(B.keys); sid = np.asarray(B.sid).astype(str)
    meta = B.P['meta']; ind = np.array([str(x) if isinstance(x, str) else '' for x in meta['industry'].tolist()]) if 'industry' in meta else np.array([''] * len(keys))
    fin_ex = np.array([s[:2] in ('28', '58') or s == '6005' or (s.isdigit() and 6015 <= int(s) <= 6026) or ('金融' in i) for s, i in zip(sid, ind)])
    odd = np.array([s[-1].isdigit() and int(s[-1]) % 2 == 1 for s in sid])
    S = engine.load_spec('x_dh5'); sim = full.FullSim(S, B)
    U = np.asarray(B.get('U'), bool); OA = np.asarray(B.get('OA'), np.float64); CAff = np.asarray(B.get('CAff'), np.float64)
    RD = [i for i in sorted(sim.rd) if d[i] >= pd.Timestamp('2008-01-01') and d[i] <= pd.Timestamp(END)]
    p = load_fin(); kix = {k: j for j, k in enumerate(keys)}
    pools = {v: {} for v in ('A30', 'A40', 'A50', 'R')}; xl = {}
    for i in RD:
        t = d[i]; q = snapshot(p, t); j = q.index.map(kix); ok = ~pd.isna(j); q = q[ok]; jj = np.asarray(j[ok], int)
        base = U[i, jj] & ~fin_ex[jj] & (q.np8.to_numpy() == 8) & np.isfinite(q.gm.to_numpy())
        gm = q.gm.to_numpy(); om = q.om.to_numpy()
        for th, nm in ((0.3, 'A30'), (0.4, 'A40'), (0.5, 'A50')): pools[nm][i] = jj[base & (gm >= th)]
        # R：同產業（現況分類）第 67 百分位；產業 < 5 家用全市場
        cand = U[i, jj] & ~fin_ex[jj] & np.isfinite(gm); df = pd.DataFrame({'j': jj[cand], 'gm': gm[cand], 'ind': ind[jj[cand]]})
        allq = df.gm.quantile(0.67); qq = df.groupby('ind').gm.transform(lambda s: s.quantile(0.67) if len(s) >= 5 else np.nan).fillna(allq)
        sel = set(df.j[df.gm >= qq])
        pools['R'][i] = np.array([x for x, b, o in zip(jj, base, om) if b and x in sel and np.isfinite(o) and o >= 0.10], int)
        xl[i] = np.asarray(sim.lists(i), int)
    # 描述：每年家數（每年最後一個換股日）、產業分布、與 X 名單重疊
    L = ['# M-298：品質股池（獨立策略方向第一步）\n']
    yrs = {}
    for i in RD: yrs[d[i].year] = i
    L.append('## 各年家數（全部代碼，每年最後一個換股日；不看報酬）\n| 年 | A30 | A40 | A50 | R |\n|---|---|---|---|---|')
    for y, i in sorted(yrs.items()): L.append(f"| {y} | {len(pools['A30'][i])} | {len(pools['A40'][i])} | {len(pools['A50'][i])} | {len(pools['R'][i])} |")
    for y in (2015, 2026):
        i = yrs[y]; vc = pd.Series(ind[pools['A40'][i]]).value_counts().head(6)
        L.append(f"\n- {y} A40 產業（現況分類）前 6：" + '、'.join(f'{k} {v}' for k, v in vc.items()))
    ov = []
    for i in RD:
        a = set(pools['A40'][i]); x = set(xl[i])
        if x: ov.append((len(a & x) / len(x), len(a & x) / max(len(a), 1), len(x)))
    ov = np.array(ov)
    L.append(f"- 觀察：與主候選名單重疊（全部代碼 2008–2026.11 平均）：X 名單在 A40 內 {ov[:,0].mean():.0%}；A40 在 X 名單內 {ov[:,1].mean():.1%}。")
    # 探索：奇數代碼 2008–15 等權組合
    fee, tax, slip = S['costs']['fee'], S['costs']['tax'], S['costs']['slip']
    E = [i for i in RD if pd.Timestamp(EXP[0]) <= d[i] <= pd.Timestamp(EXP[1])]
    first = next(i for i in E if any(odd[j] for j in pools['A40'][i]))      # 資料可得性：連 8 季獲利需累積財報，股池第一次有名單的月份起算（股池與基準同起點）
    E = [i for i in E if i >= first]
    def port(members_fn, cost=True):
        rets = []; w_old = {}
        for a, b in zip(E[:-1], E[1:]):
            ia, ib = a + 1, b + 1
            m = [j for j in members_fn(a) if odd[j] and OA[ia, j] > 0]
            if not m: rets.append((d[a], 0.0)); w_old = {}; continue
            w = 1 / len(m); r = []
            for j in m:
                ex = OA[ib, j] if OA[ib, j] > 0 else CAff[ib, j]
                r.append(ex / OA[ia, j] - 1 if np.isfinite(ex) and ex > 0 else -1.0)
            r = np.array(r); R = float(np.mean(r)); c = 0.0
            if cost:
                new = {j: w for j in m}; buy = sum(max(new.get(j, 0) - w_old.get(j, 0), 0) for j in set(new) | set(w_old))
                sell = sum(max(w_old.get(j, 0) - new.get(j, 0), 0) for j in set(new) | set(w_old)); c = buy * (fee + slip) + sell * (fee + slip + tax)
            rets.append((d[a], (1 - c) * (1 + R) - 1))
            w_old = {j: w * (1 + rr) / (1 + R) for j, rr in zip(m, r)}
        return pd.Series(dict(rets))
    def stat(s):
        e = (1 + s).cumprod(); y = len(s) / 12; cg = e.iloc[-1] ** (1 / y) - 1; md = (e / e.cummax() - 1).min(); return cg, md
    res = {nm: port(lambda i, nm=nm: pools[nm][i]) for nm in pools}
    ew = port(lambda i: np.nonzero(U[i] & ~fin_ex)[0], cost=False)
    tr = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), np.float64), index=d)
    trm = pd.Series({d[a]: float((1 + tr.iloc[a + 1:b + 1]).prod() - 1) for a, b in zip(E[:-1], E[1:])})
    R3 = pd.concat([sim.path(pp, sb, start='2005-01-01', end=END)[0] for sb in (1000, 2000, 3000) for pp in range(100)], axis=1).fillna(0).mean(axis=1)
    xm = pd.Series({d[a]: float((1 + R3.loc[d[a + 1]:d[b]]).prod() - 1) for a, b in zip(E[:-1], E[1:])})
    ce, me = stat(ew); ct, mt = stat(trm)
    L.append(f"\n- 探索期實際起點：{d[first].date()}（股池第一次有名單；股池與基準同起點）。")
    L.append(f"\n## 探索：奇數代碼 2008–15 股池等權組合（每月換股、含成本；U 等權無成本）\n- U 等權：年化 {ce:+.1%}、最大回撤 {me:.1%}；TAIEX 報酬指數（同期月窗）：{ct:+.1%}／{mt:.1%}。\n")
    L.append('| 股池 | 平均檔數 | 年化 | 最大回撤 | 相對 U 等權超額 | 相對 TAIEX 超額 | 與 X 月相關（觀察） | X 最差 10% 月份：股池 − X（觀察） |\n|---|---|---|---|---|---|---|---|')
    worst = xm.nsmallest(max(1, int(round(len(xm) * 0.1)))).index
    out = {}
    for nm, s in res.items():
        cg, md = stat(s); n = np.mean([sum(odd[pools[nm][i]]) for i in E])
        cor = s.corr(xm); dw = s.loc[worst].mean() - xm.loc[worst].mean()
        out[nm] = (cg, md, cg - ce, md, cor, dw)
        L.append(f"| {nm}{'（非時點產業，只描述）' if nm == 'R' else ''} | {n:.0f} | {cg:+.1%} | {md:.1%} | {cg - ce:+.1%} | {cg - ct:+.1%} | {cor:.2f} | {dw:+.1%} |")
    a = out['A40']; ok = a[2] > 0 and a[1] >= me
    head = (f"方向判斷{'通過 → 進 M-299' if ok else '不通過 → 本方向結案'}：A40 相對 U 等權超額 {a[2]:+.1%}、回撤 {a[1]:.1%}（U 等權 {me:.1%}）")
    L.insert(1, f'**{head}**\n')
    L.append(f"\n- X 最差 10% 月份（{len(worst)} 個月）：X 平均 {xm.loc[worst].mean():+.1%}。")
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
