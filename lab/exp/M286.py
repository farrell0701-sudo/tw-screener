# M-286：X 回撤前 2 週，X 持股、營收創高池、U、全市場的表現與廣度。描述性。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L171, M263, M264, M266
from L165 import END

W = 10


def roll_mean(A, n):
    c = np.nancumsum(np.nan_to_num(A), 0); k = np.cumsum(np.isfinite(A), 0)
    s = c.copy(); s[n:] -= c[:-n]; m = k.copy(); m[n:] -= k[:-n]
    with np.errstate(all='ignore'): out = s / m
    out[:n - 1] = np.nan; return out


def roll_max(A, n, f=np.fmax):
    out = A.copy()
    for j in range(1, n): out[j:] = f(out[j:], A[:-j])
    out[:n - 1] = np.nan; return out


def main():
    B = Base(); S = L171.XFix(B); d = pd.DatetimeIndex(B.dates); T = len(d)
    z = np.load(LAB / 'results/L174/series.npz', allow_pickle=True)
    xm = pd.Series(z['values'][:, list(z['names']).index('X')], index=pd.to_datetime(z['dates'], unit='D')).loc[:END]
    CA = np.asarray(B.F['CA'], np.float64); V = np.asarray(B.F['VALID'], bool); CA[~V] = np.nan
    _, U, _ = M264.sig_arrays(B); U = np.asarray(U, bool)
    ma20, ma50 = roll_mean(CA, 20), roll_mean(CA, 50)
    hi20, lo20 = roll_max(CA, 20, np.fmax), roll_max(CA, 20, np.fmin)
    r10 = np.full(CA.shape, np.nan); r10[W:] = CA[W:] / CA[:-W] - 1
    a20, a50 = CA > ma20, CA > ma50; nh, nl = CA >= hi20, CA <= lo20; ok = np.isfinite(CA) & np.isfinite(ma50)
    hold = np.zeros(CA.shape, bool); rpool = np.zeros(CA.shape, bool)
    for (t, c, i0, i1) in M266.cohorts(S):
        hold[i0:i1 + 1, c] = True; rpool[i0:i1 + 1, S.cands(t, 'P0')] = True
    tr = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), float), index=d).fillna(0); tr10 = ((1 + tr).cumprod()).pct_change(W).values

    def frac(mask, cond):
        m = mask & ok; n = m.sum(1)
        with np.errstate(all='ignore'): return np.where(n > 0, (cond & m).sum(1) / n, np.nan)

    def mean(mask, X):
        X = np.where(mask & ok, X, np.nan)
        with np.errstate(all='ignore'): return np.nanmean(X, 1)
    ALL = np.ones(CA.shape, bool)
    I = pd.DataFrame({
        '持股 10日報酬': mean(hold, r10), '持股 10日上漲比例': frac(hold, r10 > 0), '持股 站上MA20': frac(hold, a20), '持股 20日新高比例': frac(hold, nh),
        '營收池 站上MA20': frac(rpool, a20), 'U 站上MA20': frac(U, a20),
        '全市場 站上MA20': frac(ALL, a20), '全市場 站上MA50': frac(ALL, a50), '全市場 新高−新低': frac(ALL, nh) - frac(ALL, nl),
        '等權−加權 10日': mean(ALL, r10) - tr10}, index=d).loc['2005-03-01':END]
    eps = M263.episodes(xm); D = I.index
    starts = np.zeros(len(D), bool)
    for e in eps: starts[D.get_loc(e['peak'])] = True
    # 10 日內開始回撤：第 i 日之後 1..10 日內有前高日
    fut = np.zeros(len(D), bool)
    for k in np.where(starts)[0]: fut[max(0, k - W):k] = True
    base = fut.mean()
    L = ['# M-286：X 回撤（≥10%）前 2 週，持股、營收池與市場廣度（2005-03～2024-12）\n']
    L.append(f'回撤段 {len(eps)} 段（2005–15 {sum(e["peak"].year <= 2015 for e in eps)}、2016–24 {sum(e["peak"].year >= 2016 for e in eps)}）。無條件下，任一日之後 10 日內出現回撤前高的機率 {base:.1%}。\n')
    pct = I.rank(pct=True)
    for nm, (lo, hi) in {'全部': (2005, 2024), '2005–15': (2005, 2015), '2016–24': (2016, 2024)}.items():
        E_ = [e for e in eps if lo <= e['peak'].year <= hi]; ks = [D.get_loc(e['peak']) for e in E_]
        L.append(f'\n## {nm}（{len(E_)} 段）：中位數（括號為在全部交易日的百分位）\n')
        L.append('| 指標 | 前高前 10 日 | 前高日 | 變化 | 變化的百分位 |'); L.append('|---|---|---|---|---|')
        for c in I.columns:
            a = I[c].values; ch = a[W:] - a[:-W]; chs = pd.Series(np.r_[np.full(W, np.nan), ch]).rank(pct=True).values
            v0 = np.nanmedian([a[k - W] for k in ks]); v1 = np.nanmedian([a[k] for k in ks]); dv = np.nanmedian([a[k] - a[k - W] for k in ks])
            p0 = np.nanmedian([pct[c].values[k - W] for k in ks]); p1 = np.nanmedian([pct[c].values[k] for k in ks]); pc = np.nanmedian([chs[k] for k in ks])
            f = (lambda x: f'{x:+.1%}') if '報酬' in c or '加權' in c or '新高−' in c else (lambda x: f'{x:.0%}')
            L.append(f'| {c} | {f(v0)}（{p0:.0%}） | {f(v1)}（{p1:.0%}） | {dv*100:+.1f}pt | {pc:.0%} |')
    L.append('\n## 預測力：條件成立後 10 日內出現回撤前高的機率（全部 2005–2024；探索 2005–15／確認 2016–24）\n')
    L.append(f'無條件機率 {base:.1%}。條件＝指標水準或 10 日變化落在所有日子最高或最低 20%。\n')
    L.append('| 指標 | 條件 | 條件日比例 | 機率 | lift | 2005–15 lift | 2016–24 lift | 回撤段中命中 |'); L.append('|---|---|---|---|---|---|---|---|')
    y = pd.Series(fut, index=D); e1 = D.year <= 2015
    for c in I.columns:
        a = I[c]; ch = a - a.shift(W)
        for lab, cond in ((f'水準 前20%', a >= a.quantile(.8)), (f'水準 後20%', a <= a.quantile(.2)), (f'10日變化 前20%', ch >= ch.quantile(.8)), (f'10日變化 後20%', ch <= ch.quantile(.2))):
            cond = cond.fillna(False).values; p = y[cond].mean(); hit = sum(cond[D.get_loc(e['peak'])] for e in eps)
            l1 = y[cond & e1].mean() / y[e1].mean(); l2 = y[cond & ~e1].mean() / y[~e1].mean()
            L.append(f'| {c} | {lab} | {cond.mean():.0%} | {p:.1%} | {p/base:.2f} | {l1:.2f} | {l2:.2f} | {hit}/{len(eps)} |')
    L.append('\n## 各段明細（前高日的值；10 日變化）\n')
    cols = ['持股 10日報酬', '持股 站上MA20', '營收池 站上MA20', '全市場 站上MA20', '全市場 新高−新低', '等權−加權 10日']
    L.append('| 前高 → 谷底 | 深度 | ' + ' | '.join(cols) + ' |'); L.append('|' + '---|' * (len(cols) + 2))
    for e in eps:
        k = D.get_loc(e['peak'])
        L.append(f"| {e['peak']:%Y-%m-%d} → {e['trough']:%Y-%m-%d} | {e['depth']:.1%} | " + ' | '.join(f"{I[c].values[k]:+.2f}（{I[c].values[k]-I[c].values[k-W]:+.2f}）" for c in cols) + ' |')
    head = f'X 回撤 {len(eps)} 段；見表'
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head)


if __name__ == '__main__':
    print(main()['summary'])
