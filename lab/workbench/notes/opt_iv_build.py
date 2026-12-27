"""由 TXO 逐履約價日行情自算台指選擇權隱含波動率（快取，不入庫）。只讀到 2024-11-22（之後為大盤主題保留集）。
月合約、一般時段、每日結算價、當日有成交；到期＝第三個星期三；以買賣權平價估遠期價 F；Black-76；價外選擇權（K<F 用賣權、K>F 用買權）。
每日取前後夾住 30 日的兩個到期（距到期 ≥5 日），變異數線性內插到 30 日。
輸出：atm（價平 IV）、put1（−1 個標準差賣權 IV）、call1（＋1 個標準差買權 IV）、pcv／pco（賣買權成交量比／未平倉比，全部月合約與週合約）、term（次近月−近月 atm）。"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import ndtr
LAB = Path(__file__).resolve().parents[2]; TW = LAB.parents[1] / 'tw-data-v1.1.1' / 'staged' / 'TaiwanOptionDaily'; R_ = .01
def third_wed(p): y, m = int(p[:4]), int(p[4:6]); f = pd.Timestamp(y, m, 1); return f + pd.Timedelta(days=(2 - f.dayofweek) % 7 + 14)
def price(F, K, T, s, call): sq = s * np.sqrt(T); d1 = (np.log(F / K) + .5 * sq * sq) / sq; d2 = d1 - sq; c = np.exp(-R_ * T) * (F * ndtr(d1) - K * ndtr(d2)); return np.where(call, c, c - np.exp(-R_ * T) * (F - K))
out = []
for fp in sorted(TW.glob('*.parquet')):
    y = int(fp.stem)
    if y < 2003 or y > 2024: continue
    x = pd.read_parquet(fp, columns=['date', 'option_id', 'contract_date', 'strike_price', 'call_put', 'volume', 'settlement_price', 'open_interest', 'trading_session']); x = x[(x.option_id == 'TXO') & (x.trading_session == 'position')]; x['date'] = pd.to_datetime(x.date); x = x[x.date <= '2024-11-22']; x['cd'] = x.contract_date.astype(str)
    pc = x.groupby(['date', 'call_put'])[['volume', 'open_interest']].sum().unstack(); pcr = pd.DataFrame({'pcv': pc['volume']['put'] / pc['volume']['call'], 'pco': pc['open_interest']['put'] / pc['open_interest']['call']})
    x = x[x.cd.str.fullmatch(r'\d{6}') & (x.settlement_price > 0)].copy(); ex = {c: third_wed(c) for c in x.cd.unique()}; x['dte'] = (x.cd.map(ex) - x.date).dt.days; x = x[(x.dte >= 5) & (x.dte <= 100)]
    w = x.pivot_table(index=['date', 'cd', 'dte', 'strike_price'], columns='call_put', values='settlement_price', aggfunc='last').dropna(); w['ad'] = (w['call'] - w['put']).abs(); i = w.groupby(level=['date', 'cd']).ad.idxmin(); a = w.loc[i.to_list()].reset_index(); a['F'] = a.strike_price + np.exp(R_ * a.dte / 365) * (a['call'] - a['put'])
    z = x[x.volume > 0].merge(a[['date', 'cd', 'F']], on=['date', 'cd']); z['m'] = np.log(z.strike_price / z.F); z = z[(z.m.abs() < .25) & (((z.call_put == 'put') & (z.m <= 0)) | ((z.call_put == 'call') & (z.m > 0)))]
    F, K, T, P, c = z.F.to_numpy(), z.strike_price.to_numpy(float), z.dte.to_numpy() / 365, z.settlement_price.to_numpy(float), (z.call_put == 'call').to_numpy(); lo, hi = np.full(len(z), .02), np.full(len(z), 2.)
    for _ in range(45): md = (lo + hi) / 2; u = price(F, K, T, md, c) < P; lo, hi = np.where(u, md, lo), np.where(u, hi, md)
    z['iv'] = md; z = z[(z.iv > .03) & (z.iv < 1.9)]; r = []
    for (d_, cd, dte), g in z.groupby(['date', 'cd', 'dte']):
        g = g.sort_values('m')
        if (g.m <= 0).sum() < 2 or (g.m > 0).sum() < 2: continue
        t = lambda q: np.interp(q, g.m, g.iv); at = t(0.); s = at * np.sqrt(dte / 365); r.append((d_, dte, at, t(-s), t(s)))
    r = pd.DataFrame(r, columns=['date', 'dte', 'atm', 'put1', 'call1'])
    for d_, g in r.groupby('date'):
        g = g.sort_values('dte'); n = g[g.dte <= 30].tail(1); f = g[g.dte > 30].head(1); o = {'date': d_}
        for k in ('atm', 'put1', 'call1'):
            if len(n) and len(f): a_, b_ = n.dte.iloc[0], f.dte.iloc[0]; v = n[k].iloc[0] ** 2 * a_ + (f[k].iloc[0] ** 2 * b_ - n[k].iloc[0] ** 2 * a_) * (30 - a_) / (b_ - a_); o[k] = np.sqrt(max(v / 30, 1e-4))
            else: o[k] = (n if len(n) else f)[k].iloc[0]
        o['term'] = g.atm.iloc[1] - g.atm.iloc[0] if len(g) > 1 else np.nan; out.append({**o, **pcr.loc[d_].to_dict()})
    print(y, len(r), flush=True)
D = pd.DataFrame(out).set_index('date').sort_index(); (LAB / 'cache').mkdir(exist_ok=True); D.to_pickle(LAB / 'cache' / 'opt_iv.pkl'); print(D.describe().round(3).to_string()); print(D.groupby(D.index.year)[['atm', 'put1', 'call1']].mean().round(3).T.to_string()); print('最高', D.atm.nlargest(6).round(2).to_dict())
