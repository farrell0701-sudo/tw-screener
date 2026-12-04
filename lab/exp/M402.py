# M-402：除息前後報酬可行性粗算（奇數代碼 2005–2024）。描述性。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
from panel import twdata_path

COST = 0.0077
WIN = {'W1 ex−3開→ex+1開': ('o', -3, 'o', 1), 'W2 ex−1收→ex收': ('c', -1, 'c', 0), 'W3 ex開→ex+5收': ('o', 0, 'c', 5), 'W4 ex−3開→ex+5收': ('o', -3, 'c', 5)}
PER = {'2005–12': (2005, 2012), '2013–17': (2013, 2017), '2018–24': (2018, 2024)}


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); sid = np.asarray(B.sid).astype(str)
    U = np.asarray(B.get('U'), bool); CA = np.asarray(B.get('CAff'), np.float64); OA = np.asarray(B.get('OA'), np.float64)
    tr = pd.Series(np.asarray(B.P['index']['TAIEX_TR'].reindex(d).ffill(), np.float64), index=d).to_numpy()
    col = {}
    for j, s in enumerate(sid):
        if s[-1].isdigit() and int(s[-1]) % 2 == 1: col.setdefault(s, j)
    st = twdata_path() / 'staged'
    R = pd.read_parquet(st / 'TaiwanStockDividendResult' / 'all.parquet'); R = R[R.stock_or_cache_dividend.astype(str) == '息']
    R['date'] = pd.to_datetime(R.date); R = R[(R.date >= '2005-01-01') & (R.date <= '2024-12-31') & R.stock_id.isin(col)]
    A = pd.read_parquet(st / 'TaiwanStockDividend' / 'all.parquet', columns=['stock_id', 'CashExDividendTradingDate', 'AnnouncementDate'])
    A = A.dropna(); A['ex'] = pd.to_datetime(A.CashExDividendTradingDate, errors='coerce'); A['ann'] = pd.to_datetime(A.AnnouncementDate, errors='coerce')
    A = A.dropna().groupby(['stock_id', 'ex']).ann.min()
    rows = []; lead = []
    for r in R.itertuples():
        i = int(d.searchsorted(r.date))
        if i >= T or d[i] != r.date or i < 4 or i + 6 >= T: continue
        j = col[r.stock_id]
        if not U[i - 1, j] or not r.before_price > 0: continue
        y = float(r.stock_and_cache_dividend) / float(r.before_price)
        a = A.get((r.stock_id, r.date))
        if a is not None and pd.notna(a): lead.append(int(d.searchsorted(r.date) - d.searchsorted(a)))
        row = dict(y=y, yr=r.date.year)
        for nm, (k0, o0, k1, o1) in WIN.items():
            p0 = OA[i + o0, j] if k0 == 'o' else CA[i + o0, j]; p1 = OA[i + o1, j] if k1 == 'o' else CA[i + o1, j]
            b0 = tr[i + o0 - 1] if k0 == 'o' else tr[i + o0]; b1 = tr[i + o1 - 1] if k1 == 'o' else tr[i + o1]   # 開盤進出以前一日收盤近似指數
            ok = p0 > 0 and p1 > 0 and np.isfinite(p0) and np.isfinite(p1)
            row[nm] = p1 / p0 - 1 if ok else np.nan; row[nm + '_x'] = (p1 / p0 - 1) - (b1 / b0 - 1) if ok else np.nan
        rows.append(row)
    D = pd.DataFrame(rows); D['組'] = pd.cut(D.y, [-1, 0.03, 0.05, 9], labels=['<3%', '3–5%', '≥5%'], right=False)
    L = ['# M-402：除息前後報酬可行性粗算（奇數代碼 2005–2024，現金除息）\n', f'事件 {len(D)} 筆；超額＝減同窗口加權報酬指數；來回成本 0.77% 未扣（看毛超額能否支付）。\n']
    lead = np.array(lead); L.append(f'- 除息日距公告日（交易日）：中位數 {np.median(lead):.0f}；≥ 5 日的比例 {(lead >= 5).mean():.0%}（{len(lead)} 筆可對上）。\n')
    L.append('| 殖利率組 | 窗口 | 事件 | 平均總報酬 | 中位數 | 平均超額 | 超額 > 0.77% 比例 | ' + ' | '.join(f'{p} 平均超額' for p in PER) + ' |')
    L.append('|' + '---|' * (7 + len(PER)))
    ok = False; best = None
    for g in ['<3%', '3–5%', '≥5%']:
        S = D[D['組'] == g]
        for nm in WIN:
            x = S[nm + '_x'].dropna(); pp = [S[(S.yr >= a) & (S.yr <= b)][nm + '_x'].mean() for a, b in PER.values()]
            L.append(f"| {g} | {nm} | {len(x)} | {S[nm].mean():+.2%} | {S[nm].median():+.2%} | {x.mean():+.2%} | {(x > COST).mean():.0%} | " + ' | '.join(f'{v:+.2%}' for v in pp) + ' |')
            if g != '<3%':
                hit = x.mean() >= 0.01 and sum(v >= COST for v in pp) >= 2
                if best is None or x.mean() > best[2]: best = (g, nm, x.mean())
                ok |= hit
    head = f"可行性{'通過 → 值得開方向' if ok else '不通過 → 策略一不開'}；殖利率 ≥ 3% 最佳：{best[0]} {best[1]} 平均超額 {best[2]:+.2%}"
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
