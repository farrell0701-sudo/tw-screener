# M-500：黃金趨勢（TGF，1／3／12 個月各 1/3，月底訊號、隔日開盤調整）；定義與標準見 registry_M.md
# M500_STAGE=1（預設）：只讀 2008～2015；=2：讀到 2024-11-24（只有第一段三條全過才可以執行）
import os, glob
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]; DS = Path('/home/claude/tw-data-v1.1.1/staged'); STAGE = int(os.environ.get('M500_STAGE', '1')); CUT = pd.Timestamp('2015-12-31' if STAGE == 1 else '2024-11-24'); S1, S2 = ('2009-02-01', '2015-12-31'), ('2016-01-01', '2024-11-24'); COST = .0005


def load():
    f = pd.concat([pd.read_parquet(p) for y in range(2008, CUT.year + 1) for p in glob.glob(str(DS / f'TaiwanFuturesDaily/**/{y}.parquet'), recursive=True)])
    f = f[(f.futures_id == 'TGF') & (f.trading_session == 'position') & f.contract_date.astype(str).str.fullmatch(r'\d{6}')].copy(); f['date'] = pd.to_datetime(f.date); f = f[f.date <= CUT]; assert f.date.max() <= CUT
    P = f.pivot(index='date', columns='contract_date', values='settlement_price').sort_index(); O = f.pivot(index='date', columns='contract_date', values='open').reindex(P.index); P, O = P.where(P > 0), O.where(O > 0); days = P.index
    s = pd.read_parquet(DS / 'TaiwanFuturesFinalSettlementPrice/all.parquet'); s = s[s.futures_id == 'TGF']; st = {str(m): pd.Timestamp(str(d)[:10]) for m, d in zip(s.contract_month, s.date)}; cs = [c for c in P.columns if int(c[4:]) % 2 == 0]
    out = {c: int(days.searchsorted(st[c])) - 1 - 5 if st[c] <= days[-1] else 10 ** 9 for c in cs}                      # 換出日＝最後交易日前第 5 個交易日（結算後改持下一個）
    n = len(days); held = []; k = 0                                                    # held[t]＝t 日「盤中」持有的合約
    for t in range(n):
        while k < len(cs) - 1 and out[cs[k]] < t: k += 1
        held.append(cs[k])
    return days, P, O, held


def series(days, P, O, held):
    n = len(days); r1, r2 = np.zeros(n), np.zeros(n); roll = np.zeros(n, bool); miss = 0   # r1＝前結算→開盤、r2＝開盤→結算（同一合約）
    for t in range(1, n):
        c = held[t]; p0, o, p1 = P.at[days[t - 1], c], O.at[days[t], c], P.at[days[t], c]; roll[t] = held[t] != held[t - 1]; assert p0 == p0 and p1 == p1, (days[t], c)
        if not o == o: o = p0; miss += 1
        r1[t], r2[t] = o / p0 - 1, p1 / o - 1
    idx = np.cumprod((1 + r1) * (1 + r2)); return r1, r2, roll, idx, miss


def signal(days, idx, ks):
    me = np.r_[np.nonzero(np.diff(days.month) != 0)[0], []].astype(int); v = idx[me]; o = {}   # 月底（不含資料最後一天：下一日沒有成交）
    for i, t in enumerate(me):
        if i >= 12 and all(i - k >= 0 for k in ks): o[t] = np.mean([np.sign(v[i] / v[i - k] - 1) for k in ks])
    return o


def run(days, r1, r2, roll, sig, cost=COST, longonly=False):
    n = len(days); g, k, pos = np.zeros(n), np.zeros(n), np.zeros(n); p = 0.
    for t in range(1, n):
        q = sig.get(t - 1); new = p if q is None else (max(q, 0) if longonly else q)
        if roll[t]: k[t] += 2 * cost * abs(p)
        g[t] = p * r1[t] + (new * r2[t]) * (1 + p * r1[t]); k[t] += cost * abs(new - p); p = new; pos[t] = p
    return g - k, g, pos


sh = lambda v: v.mean() / v.std() * 246 ** .5 if v.std() > 0 else np.nan; eq = lambda v: np.cumprod(1 + v); mdd = lambda v: (eq(v) / np.maximum.accumulate(np.r_[1, eq(v)])[1:] - 1).min(); ann = lambda v: eq(v)[-1] ** (246 / len(v)) - 1


def main():
    days, P, O, held = load(); r1, r2, roll, idx, miss = series(days, P, O, held); V = {'主規則 1/3/12 多空': (signal(days, idx, (1, 3, 12)), False), '只做多': (signal(days, idx, (1, 3, 12)), True), '只看 1 個月': (signal(days, idx, (1,)), False), '只看 3 個月': (signal(days, idx, (3,)), False), '只看 12 個月': (signal(days, idx, (12,)), False)}
    R = {k: run(days, r1, r2, roll, s, longonly=l) for k, (s, l) in V.items()}; one = {t: 1. for t in V['主規則 1/3/12 多空'][0]}; R['一直持有黃金'] = run(days, r1, r2, roll, one); R3 = run(days, r1, r2, roll, V['主規則 1/3/12 多空'][0], cost=3 * COST)
    B = pd.read_pickle(LAB / 'cache/x1sp_daily.pkl')['組合']; B = B[B.index <= CUT].reindex(days).fillna(0).to_numpy(); mon = np.asarray(days.to_period('M').astype(str)); wk = np.asarray(days.to_period('W').astype(str)); segs = [('第一段 2009-02～2015-12', S1)] + ([('第二段 2016-01～2024-11-24', S2), ('全期', (S1[0], S2[1]))] if STAGE == 2 else [])
    ag = lambda v, key: pd.Series(np.log1p(v)).groupby(key).sum(); L = [f'# M-500：黃金趨勢（階段 {STAGE}）\n']; J = {}
    for nm, (a, b) in segs:
        m = np.asarray((days >= a) & (days <= b)); x = B[m]; Mx = ag(x, mon[m]); wx = ag(x, wk[m]); rows = []; base = .75 * x
        for k, (v, g, p) in list(R.items()) + [('主規則 成本 3 倍', R3)]:
            v = v[m]; Mv = ag(v, mon[m]); wv = ag(v, wk[m]); mix = base + .25 * v
            rows.append({'版本': k, '年化%': ann(v) * 100, '淨夏普': sh(v), '毛夏普': sh(g[m]), '回撤%': mdd(v) * 100, '月勝率%': (Mv > 0).mean() * 100, '平均部位': p[m].mean(), '年調整量': np.abs(np.diff(p[m])).sum() / m.sum() * 246, '月相關': np.corrcoef(Mv, Mx)[0, 1], '最差10%月': np.expm1(Mv[Mx <= Mx.quantile(.1)]).mean() * 100, '日相關': np.corrcoef(v, x)[0, 1], '最差10%週': np.expm1(wv[wx <= wx.quantile(.1)]).mean() * 100, '組合夏普差': sh(mix) - sh(base), '組合回撤差': (mdd(mix) - mdd(base)) * 100})
        T = pd.DataFrame(rows).set_index('版本'); J[nm] = T; L += [f'\n## {nm}（{int(m.sum())} 日；X1＋SP 75%＋現金：夏普 {sh(base):.2f}、回撤 {mdd(base) * 100:.1f}%；月數 {len(Mx)}）\n', '```', T.round(2).to_string(), '```']; v = R['主規則 1/3/12 多空'][0]; y = np.asarray(days.year)
        L.append('- 主規則分年淨%：' + '、'.join(f'{q} {(np.prod(1 + v[m & (y == q)]) - 1) * 100:+.1f}' for q in sorted(set(y[m])))); h = R['一直持有黃金'][0]; L.append('- 一直持有分年淨%：' + '、'.join(f'{q} {(np.prod(1 + h[m & (y == q)]) - 1) * 100:+.1f}' for q in sorted(set(y[m]))))
        pr, rr = R['主規則 1/3/12 多空'][2][m], ((1 + r1) * (1 + r2) - 1)[m]; rng = np.random.default_rng(500); z = lambda q: (q * rr).mean() / (q * rr).std(); sf = np.array([z(np.roll(pr, int(j))) for j in rng.integers(20, m.sum() - 20, 2000)]); J[nm + '平移'] = (sf < z(pr)).mean() * 100; L.append(f'- 部位整段平移：勝過 {J[nm + "平移"]:.0f}%'); c = Mx.nsmallest(5).index; Mv = ag(v[m], mon[m]); L.append('- X1＋SP 最差 5 個月（當月黃金趨勢）：' + '、'.join(f'{q} {np.expm1(Mx[q]) * 100:.1f}%（{np.expm1(Mv[q]) * 100:+.1f}%）' for q in c)); lg, st_ = pr > 0, pr < 0; L.append(f'- 做多的日子 {lg.mean():.0%}、每日毛 {(pr * rr)[lg].mean() * 1e4:+.2f}bp；做空 {st_.mean():.0%}、{(pr * rr)[st_].mean() * 1e4:+.2f}bp')
    a = J[segs[0][0]].loc['主規則 1/3/12 多空']; C = [('1 淨夏普 >0', a['淨夏普'] > 0), ('4 月相關 <0.20', a['月相關'] < .2), ('6 加入後夏普多 ≥0.05、回撤不加深超過 1 點', a['組合夏普差'] >= .05 and a['組合回撤差'] >= -1)]; ok = all(c for _, c in C); ck = lambda q: '✓' if q else '✗'; hd = f'第一段 {"通過，可打開第二段" if ok else "不通過，停止、不打開第二段"} {"".join(ck(c) for _, c in C)}'
    L.insert(1, f'**{hd}**\n'); L[2:2] = [f'- 標準 {n}：{ck(c)}' for n, c in C]; sg = V['主規則 1/3/12 多空'][0]; t0 = sorted(sg)[30]; L += ['\n## 核對\n', f'- 換月 {int(roll.sum())} 次，例：' + '、'.join(f'{days[t].date()} {held[t - 1]}→{held[t]}' for t in np.nonzero(roll)[0][5:8]) + f'；開盤缺值 {miss} 日；資料 {days[0].date()}～{days[-1].date()}', f'- 抽查 {days[t0].date()} 月底：連續價 1／3／12 個月前比值算出部位 {sg[t0]:+.2f}，{days[t0 + 1].date()} 開盤 {O.at[days[t0 + 1], held[t0 + 1]]:.1f} 調整']
    return dict(summary='\n'.join(L) + '\n', n_variants=0, headline=f'黃金趨勢 {hd}：淨夏普 {a["淨夏普"]:.2f}、月相關 {a["月相關"]:+.2f}、組合夏普差 {a["組合夏普差"]:+.2f}', J=J)


if __name__ == '__main__': print(main()['summary'])
