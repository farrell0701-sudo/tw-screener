# M-422：空頭觸發後，績優股中跌深 vs 少跌的後續報酬（實盤觸發 −20%／−15%，與事後最低點對照）。
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup
import M120

HS = [60, 120, 250]; END = pd.Timestamp('2024-11-24')


def eps_table():
    fr = []
    for f in sorted(glob.glob(str(M120.TWD / 'derived' / 'financials' / '*.parquet'))):
        if int(Path(f).stem) < 2006: continue
        x = pd.read_parquet(f, columns=['security_key', 'statement', 'period_end', 'type', 'origin_name', 'value', 'available_date'])
        fr.append(x[(x.statement == 'income') & (x.type == 'EPS') & x.security_key.notna() & x.security_key.ne('')])
    e = pd.concat(fr); e['period_end'] = pd.to_datetime(e.period_end); e['available_date'] = pd.to_datetime(e.available_date)
    return e.groupby(['security_key', 'period_end']).agg(eps=('value', 'last'), av=('available_date', 'max')).reset_index().sort_values('period_end')


def main():
    B, d, fs = setup(); T = len(d); U, OA = fs.U, fs.OA; keys = pd.Index(np.asarray(B.keys).astype(str))
    CA = np.asarray(B.get('CAff'), np.float64); AMT = np.asarray(B.F['AMT20'], np.float64)
    H250 = pd.DataFrame(CA).rolling(250, min_periods=120).max().to_numpy()
    P = B.P['index']['TAIEX_P'].reindex(d).ffill(); PH = P.rolling(250, min_periods=120).max()
    E = eps_table()
    def quality(i):
        t = d[i]; s = E[E.av < t].groupby('security_key').tail(4)
        g = s.groupby('security_key').eps.agg(['count', 'min']); ok = g[(g['count'] == 4) & (g['min'] > 0)].index
        q = keys.isin(ok); a = np.where(U[i], AMT[i - 1], np.nan); med = np.nanmedian(a)
        return q & U[i] & (AMT[i - 1] >= med)
    def events(th):
        ev = []; armed = True
        for i in range(260, T):
            if d[i] > END: break
            dd = P.iloc[i - 1] / PH.iloc[i - 1] - 1
            if armed and dd <= th: ev.append(i); armed = False
            elif not armed and dd >= -0.10: armed = True
        return ev
    def trough(i):
        j = i
        while j < T - 1 and P.iloc[j] / PH.iloc[j] - 1 < -0.10 and d[j] <= END: j += 1
        return i + int(np.argmin(P.iloc[i:j + 1].to_numpy())) if j > i else i
    def grp(i, label):
        q = quality(i); js = np.nonzero(q & np.isfinite(CA[i - 1]) & (OA[i + 1] > 0) & np.isfinite(H250[i - 1]))[0]
        if len(js) < 30: return []
        own = CA[i - 1][js] / H250[i - 1][js] - 1; rk = pd.Series(own).rank(pct=True).to_numpy()
        out = []
        for g, s in (('跌深 1/3', rk <= 1 / 3), ('少跌 1/3', rk > 2 / 3)):
            sel = js[s]; rec = dict(ev=label, t=d[i].date(), idx_dd=P.iloc[i - 1] / PH.iloc[i - 1] - 1, g=g, n=len(sel), own=own[s].mean())
            for h in HS:
                k = min(i + 1 + h, T - 1); o = OA[k].copy(); bad = ~(o > 0); o[bad] = CA[k][bad]
                with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
                ok = U[i] & (OA[i + 1] > 0) & np.isfinite(r); rec[f'r{h}'] = np.nanmean(r[sel]); rec[f'x{h}'] = np.nanmean(r[sel]) - r[ok].mean()
            k2 = min(i + 121, T - 1); seg = CA[i + 1:k2, :][:, sel] / OA[i + 1][sel]
            with np.errstate(all='ignore'): rec['dd120'] = np.nanmedian(np.nanmin(seg, axis=0) - 1)
            out.append(rec)
        return out
    rows = []
    for nm, th in (('主版本 −20% 觸發', -0.20), ('次版本 −15% 觸發', -0.15)):
        for i in events(th): rows += [dict(ver=nm, **r) for r in grp(i, f'{d[i]:%Y-%m}')]
    for i in events(-0.20):
        j = trough(i); rows += [dict(ver='事後最低點（後見之明）', **r) for r in grp(j, f'{d[i]:%Y-%m} 底 {d[j]:%Y-%m-%d}')]
    D = pd.DataFrame(rows)
    L = ['# M-422：空頭後績優股 跌深 vs 少跌（2008～2024-11-24；績優＝近 4 季 EPS 皆 > 0 且成交值前 50%）\n']
    verdict = None
    for ver in D.ver.unique():
        s = D[D.ver == ver]
        L.append(f'\n## {ver}\n| 事件 | 進場日 | 指數距高 | 組 | 檔數 | 自身距高 | 60 日 | 120 日 | 250 日 | 250 日超額 | 120 日內再跌（中位數） |\n|' + '---|' * 11)
        for _, r in s.iterrows():
            L.append(f"| {r.ev} | {r.t} | {r.idx_dd:.0%} | {r.g} | {r.n} | {r.own:.0%} | {r.r60:+.1%} | {r.r120:+.1%} | {r.r250:+.1%} | {r.x250:+.1%} | {r.dd120:.1%} |")
        w = s.pivot_table(index='ev', columns='g', values='r250'); xd = s[s.g == '跌深 1/3'].x250.mean()
        hit = ((w['跌深 1/3'] - w['少跌 1/3']) >= 0.20).mean()
        L.append(f'\n跌深 − 少跌 250 日差：' + '、'.join(f'{e} {v:+.1%}' for e, v in (w['跌深 1/3'] - w['少跌 1/3']).items()) + f'；差 ≥ +20pt 的事件比例 {hit:.0%}；跌深組平均 250 日超額 {xd:+.1%}')
        if ver.startswith('主版本'): verdict = hit >= 2 / 3 and xd > 0
    head = f"實盤觸發版本：{'現象屬實' if verdict else '現象不成立（實盤可用版本）'}"
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
