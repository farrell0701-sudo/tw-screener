# M-471：2005–15 與 2016–2024/11 的台股結構，與 T1、T2、X1 表現（描述性；登記見 registry_M.md M-471）
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd

LAB = Path(__file__).resolve().parents[1]; ROOT = LAB.parent
sys.path.insert(0, str(LAB / 'data'))
import panel as PN

CUT = pd.Timestamp('2024-11-24')
SEGS = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–24/11': ('2016-01-01', '2024-11-24')}


def tw_path():
    import tomllib
    c = tomllib.load(open(LAB / 'config.toml', 'rb'))['data']
    return (ROOT / c['twdata']).resolve()


def met_daily(r):
    r = r.dropna(); eq = (1 + r).cumprod(); yrs = len(r) / 252
    ann = eq.iloc[-1] ** (1 / yrs) - 1; mdd = (eq / eq.cummax() - 1).min()
    return ann, mdd, ann / -mdd, r.std() * np.sqrt(252)


def tstat(x):
    x = pd.Series(x).dropna(); return x.mean() / (x.std() / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


def main():
    P = PN.load(['C', 'AF', 'TRD', 'EMG'])
    d = P['dates']; keep = d <= CUT; d = d[keep]
    C = np.asarray(P['C'][keep], dtype=np.float64); AF = np.asarray(P['AF'][keep]); TRD = np.asarray(P['TRD'][keep]); EMG = np.asarray(P['EMG'][keep])
    meta = P['meta']; sid = meta.stock_id.astype(str).to_numpy()
    ok = TRD & ~EMG
    adj = np.where(ok, C * AF, np.nan)
    A = pd.DataFrame(adj, index=d, columns=sid)
    Af = A.ffill(limit=10)
    tr = P['index']['TAIEX_TR'].reindex(d)

    # 市值（月底）
    D = tw_path()
    mv = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(D / 'staged/TaiwanStockMarketValue/*.parquet')))])
    mv['date'] = pd.to_datetime(mv.date); mv = mv[(mv.date <= CUT) & mv.stock_id.isin(set(sid))]
    MV = mv.pivot_table(index='date', columns='stock_id', values='market_value', aggfunc='last').reindex(d).ffill(limit=5)
    MV = MV.reindex(columns=sid)
    MV = MV.where(pd.DataFrame(ok, index=d, columns=sid))

    me = d.to_series().groupby(d.to_period('M')).max()            # 每月最後交易日
    Pm = Af.loc[me.values]; Pm.index = me.index
    Rm = Pm / Pm.shift(1) - 1                                       # 個股月報酬（前月底有價者）
    MVm = MV.loc[me.values]; MVm.index = me.index; W = MVm.shift(1)
    valid = Rm.notna() & W.notna()
    ew = Rm.where(valid).mean(axis=1)
    cw = (Rm.where(valid) * W.where(valid)).sum(axis=1) / W.where(valid).sum(axis=1)
    trm = tr.loc[me.values]; trm.index = me.index; trm = trm / trm.shift(1) - 1
    tot = MVm.sum(axis=1); tsmc_sh = MVm['2330'] / tot
    top10 = MVm.apply(lambda r: r.nlargest(10).sum(), axis=1) / tot
    tsmc_contrib = (W['2330'] / W.where(valid).sum(axis=1)) * Rm['2330']
    # 動能 12−1、反轉、規模、分散度
    mom = Pm.shift(1) / Pm.shift(12) - 1
    def qspread(sig, hi=True):
        out = {}
        for t in Rm.index:
            s = sig.loc[t]; r = Rm.loc[t]; m = s.notna() & r.notna() & valid.loc[t]
            if m.sum() < 100: continue
            q = pd.qcut(s[m].rank(method='first'), 5, labels=False)
            g = r[m].groupby(q).mean(); out[t] = g
        return pd.DataFrame(out).T
    MOMQ = qspread(mom); REVQ = qspread(Rm.shift(1)); SIZEQ = qspread(W)
    momspread = MOMQ[4] - MOMQ[0]; rev = REVQ[0] - REVQ[4]
    disp = Rm.where(valid).std(axis=1)
    # 每日：站上自身 200 日線比例
    ma200 = Af.rolling(200, min_periods=150).mean()
    above = ((Af > ma200) & ma200.notna()).sum(axis=1) / ma200.notna().sum(axis=1)
    tr200 = tr > tr.rolling(200).mean()

    L = ['# M-471：台股結構（2005–15 vs 2016–2024/11）與 T1、T2、X1 表現（tw-data v1.1.1；截至 2024-11-24）\n',
         '## 1. 大盤結構\n']
    rows = []
    for k, (a, b) in SEGS.items():
        r = tr.pct_change().loc[a:b]; ann, mdd, cal, vol = met_daily(r)
        eq = (1 + r).cumprod(); dd = eq / eq.cummax() - 1
        # 回檔次數：回撤從 0 跌破門檻算一次，回到新高才重置
        def ndd(th):
            n = 0; armed = True
            for v in dd:
                if armed and v <= -th: n += 1; armed = False
                if v == 0: armed = True
            return n
        m = trm.loc[pd.Period(a, 'M'):pd.Period(b, 'M')]
        mm = lambda s: s.loc[pd.Period(a, 'M'):pd.Period(b, 'M')]
        yrs = len(m) / 12
        ewa = (1 + mm(ew)).prod() ** (1 / yrs) - 1; cwa = (1 + mm(cw)).prod() ** (1 / yrs) - 1
        tsc = (1 + mm(tsmc_contrib)).prod() ** (1 / yrs) - 1
        sz = {q: (1 + mm(SIZEQ[q])).prod() ** (1 / yrs) - 1 for q in range(5)}
        yr_up = Rm.where(valid).loc[pd.Period(a, 'M'):pd.Period(b, 'M')]
        yu = [((1 + g).prod() - 1 > 0)[g.notna().sum() >= 6].mean() for _, g in yr_up.groupby(yr_up.index.year)]
        rows.append([k, f'{ann:+.1%}', f'{vol:.1%}', f'{mdd:.1%}', f'{cal:.2f}', f'{tr200.loc[a:b].mean():.0%}', f'{ndd(.10)}／{ndd(.20)}',
                     f'{m.autocorr():+.2f}', f'{tsmc_sh.loc[pd.Period(a, "M")]:.1%}→{tsmc_sh.loc[pd.Period(b, "M")]:.1%}（平均 {mm(tsmc_sh).mean():.1%}）',
                     f'{mm(top10).mean():.1%}', f'{tsc:+.1%}', f'{ewa:+.1%}', f'{cwa:+.1%}', f'{above.loc[a:b].mean():.0%}', f'{np.median(yu):.0%}',
                     '／'.join(f'{sz[q]:+.0%}' for q in range(5)), f'{mm(momspread).mean():+.2%}（t {tstat(mm(momspread)):.1f}）',
                     f'{mm(rev).mean():+.2%}（t {tstat(mm(rev)):.1f}）', f'{mm(disp).median():.1%}',
                     f'{(mm(ew) > mm(cw)).mean():.0%}'])
    hdr = ['區段', '報酬指數年化', '年化波動', '最大回撤', 'Calmar', '站上 200 日線天數', '≥10%／≥20% 回檔次數', '月報酬自相關',
           '台積電市值占比（期初→期末）', '前 10 大占比平均', '台積電對市值加權報酬的貢獻（年化）', '全體等權年化', '全體市值加權年化（自算）',
           '平均站上自身 200 日線的股票比例', '每年上漲股票比例（中位數）', '規模五分位年化（小→大）', '動能 12−1 Q5−Q1 月價差',
           '1 個月反轉 Q1−Q5 月價差', '個股月報酬分散度（中位數）', '等權勝市值加權的月份比例']
    L.append('| 指標 | ' + ' | '.join(r[0] for r in rows) + ' |\n|---|' + '---|' * len(rows))
    for i, h in enumerate(hdr[1:], 1):
        L.append(f'| {h} | ' + ' | '.join(r[i] for r in rows) + ' |')

    # 逐年：台積電占比、等權 vs 加權、動能價差、分散度
    L.append('\n### 逐年\n')
    L.append('| 年 | 報酬指數 | 全體等權 | 市值加權 | 台積電占比（年底） | 台積電貢獻 | 動能價差（年累計） | 分散度中位數 |\n|---|---|---|---|---|---|---|---|')
    for y in range(2005, 2025):
        sl = lambda s: s[s.index.year == y]
        L.append(f'| {y} | {(1 + sl(trm)).prod() - 1:+.1%} | {(1 + sl(ew)).prod() - 1:+.1%} | {(1 + sl(cw)).prod() - 1:+.1%} | {sl(tsmc_sh).iloc[-1]:.1%} | '
                 f'{(1 + sl(tsmc_contrib)).prod() - 1:+.1%} | {sl(momspread).sum():+.1%} | {sl(disp).median():.1%} |')

    # ── 策略
    def ser(key, name):
        z = np.load(LAB / 'results' / key / 'series.npz', allow_pickle=True)
        i = list(map(str, z['names'])).index(name); dd_ = pd.DatetimeIndex(z['dates'].astype('datetime64[D]'))
        v = z['values']; v = v[:, i] if v.ndim == 2 and v.shape[0] == len(dd_) else v[i]
        return pd.Series(v, index=dd_).loc[:CUT]
    S = {'T1（舊 V4.1）': ser('L163', 'V_A'), 'T2（舊 X1）': ser('L163', 'X_A'), 'X1 主候選': ser('M294', 'x_dh5_det'), '合併版 T2＋T1': ser('L163', 'merge_A')}
    SM = {k: (1 + s).groupby(s.index.to_period('M')).prod() - 1 for k, s in S.items()}
    L.append('\n## 2. 策略表現\n')
    L.append('| 策略 | 區段 | 年化 | 最大回撤 | Calmar | 月 beta | 年化 alpha（對報酬指數） | 上漲月捕獲 | 下跌月捕獲 | 相對全體等權年化超額 |\n|---|---|---|---|---|---|---|---|---|---|')
    for k in S:
        for seg, (a, b) in SEGS.items():
            ann, mdd, cal, _ = met_daily(S[k].loc[a:b])
            x = SM[k].loc[pd.Period(a, 'M'):pd.Period(b, 'M')]; y = trm.reindex(x.index); e = ew.reindex(x.index)
            beta = np.cov(x, y)[0, 1] / y.var(); alpha = (x.mean() - beta * y.mean()) * 12
            up = x[y > 0].mean() / y[y > 0].mean(); dn = x[y < 0].mean() / y[y < 0].mean()
            yrs = len(x) / 12; exc = (1 + x).prod() ** (1 / yrs) - (1 + e).prod() ** (1 / yrs)
            L.append(f'| {k} | {seg} | {ann:+.1%} | {mdd:.1%} | {cal:.2f} | {beta:.2f} | {alpha:+.1%} | {up:.0%} | {dn:.0%} | {exc:+.1%} |')
    L.append('\n三策略月報酬相關（T1–T2／T1–X1／T2–X1）：' + '；'.join(
        f'{seg} ' + '／'.join(f'{SM[p].loc[pd.Period(a, "M"):pd.Period(b, "M")].corr(SM[q].loc[pd.Period(a, "M"):pd.Period(b, "M")]):.2f}'
                              for p, q in (('T1（舊 V4.1）', 'T2（舊 X1）'), ('T1（舊 V4.1）', 'X1 主候選'), ('T2（舊 X1）', 'X1 主候選')))
        for seg, (a, b) in SEGS.items()))

    L.append('\n## 3. 狀態分組：策略月超額（減報酬指數）平均（t）\n')
    states = {
        '大盤上漲月／下跌月': trm > 0,
        '漲勢廣（等權勝加權）／集中（加權勝等權）': ew > cw,
        '動能價差為正／為負': momspread > 0,
        '分散度高／低（該段中位數）': None,
    }
    L.append('| 策略 | 區段 | ' + ' | '.join(states) + ' |\n|---|---|' + '---|' * len(states))
    for k in ['T1（舊 V4.1）', 'T2（舊 X1）', 'X1 主候選']:
        for seg, (a, b) in SEGS.items():
            pa, pb = pd.Period(a, 'M'), pd.Period(b, 'M')
            x = (SM[k] - trm.reindex(SM[k].index)).loc[pa:pb]; cells = []
            for nm, st in states.items():
                if st is None:
                    dd_ = disp.loc[pa:pb]; st = dd_ > dd_.median()
                st = st.reindex(x.index).fillna(False)
                g1, g0 = x[st], x[~st]
                cells.append(f'{g1.mean():+.2%}（{tstat(g1):.1f}）／{g0.mean():+.2%}（{tstat(g0):.1f}）')
            L.append(f'| {k} | {seg} | ' + ' | '.join(cells) + ' |')
    L.append('\n各狀態月數（兩段）：' + '；'.join(
        f'{seg}：上漲 {(trm.loc[pd.Period(a, "M"):pd.Period(b, "M")] > 0).sum()}、漲勢廣 {(ew > cw).loc[pd.Period(a, "M"):pd.Period(b, "M")].sum()}、動能正 {(momspread > 0).reindex(trm.index).loc[pd.Period(a, "M"):pd.Period(b, "M")].sum()}、共 {len(trm.loc[pd.Period(a, "M"):pd.Period(b, "M")])}'
        for seg, (a, b) in SEGS.items()))

    # 逐年策略 vs 報酬指數
    L.append('\n## 4. 逐年報酬\n')
    ks = list(S)
    L.append('| 年 | 報酬指數 | 全體等權 | ' + ' | '.join(ks) + ' |\n|---|---|---|' + '---|' * len(ks))
    for y in range(2005, 2025):
        L.append(f'| {y} | {(1 + trm[trm.index.year == y]).prod() - 1:+.1%} | {(1 + ew[ew.index.year == y]).prod() - 1:+.1%} | '
                 + ' | '.join(f'{(1 + S[k][S[k].index.year == y]).prod() - 1:+.1%}' for k in ks) + ' |')

    head = (f'台積電占比 {tsmc_sh.loc[pd.Period("2005-01", "M")]:.0%}→{tsmc_sh.loc[pd.Period("2024-11", "M")]:.0%}；'
            f'動能價差 {momspread.loc[:pd.Period("2015-12", "M")].mean():+.2%}/{momspread.loc[pd.Period("2016-01", "M"):].mean():+.2%}')
    return dict(summary='\n'.join(L), headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
