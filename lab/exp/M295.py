# M-295：主候選換基準後的超額（TAIEX／櫃買／U 等權／營收池等權）＋ DSR 試驗數敏感度。描述性。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E

START, END = '2005-01-01', '2026-11-13'
SEEDS = (1000, 2000, 3000); NP = 100
SEGS = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24': ('2021-01-01', '2024-12-31'),
        '2025–26.11（保留集）': ('2025-01-01', END), '全期': (START, END)}


def nw_t(y, x, lag=3):
    X = np.column_stack([np.ones(len(x)), x]); b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; n = len(y)
    XtX = np.linalg.inv(X.T @ X); S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lag + 1):
        w = 1 - L / (lag + 1); G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None]); S += w * (G + G.T)
    V = XtX @ S @ XtX; return b, b / np.sqrt(np.diag(V))


def monthly(r): return (1 + r).groupby(r.index.to_period('M')).prod() - 1


def cagr(r): r = r.dropna(); return (1 + r).prod() ** (252 / len(r)) - 1 if len(r) > 20 else np.nan


def dimson(r, b):
    X = np.column_stack([np.ones(len(b)), b, b.shift(1).fillna(0), b.shift(2).fillna(0)]); c = np.linalg.lstsq(X, r.to_numpy(), rcond=None)[0]; return c[1:].sum()


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates)
    idx = B.P['index']; tr = lambda c: idx[c].reindex(d).ffill().pct_change().fillna(0)
    bm = {'TAIEX 加權報酬': tr('TAIEX_TR'), '櫃買報酬': tr('TPEx_TR')}
    U = np.asarray(B.get('U'), bool); CA = np.asarray(B.get('CAff'), np.float64)
    with np.errstate(all='ignore'): rr = CA[1:] / CA[:-1] - 1
    rr = np.clip(rr, -0.5, 1.0); m = U[:-1] & np.isfinite(rr)
    ew = np.where(m.sum(1) > 0, np.where(m, rr, 0).sum(1) / np.maximum(m.sum(1), 1), 0.0)
    bm['U 等權'] = pd.Series(np.r_[0.0, ew], index=d)
    S = engine.load_spec('x_dh5')
    Sp = dict(S, filters=[], weight={'kind': 'equal_min_n', 'min_n': 1}, costs={'fee': 0.0, 'tax': 0.0, 'slip': 0.0})
    bm['營收池等權（無成本）'] = full.FullSim(Sp, B).path(0, 0, start=START, end=END, skip=0.0, offset=False)[0]
    sim = full.FullSim(S, B)
    R = pd.concat([sim.path(p, sb, start=START, end=END)[0] for sb in SEEDS for p in range(NP)], axis=1).fillna(0)
    strat = R.mean(axis=1); det = sim.path(0, 0, start=START, end=END, skip=0.0, offset=False)[0]
    rows = []
    for bn, b in bm.items():
        b = b.reindex(strat.index).fillna(0)
        for sn, (lo, hi) in SEGS.items():
            s_, b_ = strat.loc[lo:hi], b.loc[lo:hi]; ms, mb = monthly(s_), monthly(b_)
            (a, be), (ta, _) = nw_t(ms.to_numpy(), mb.to_numpy())
            rows.append(dict(基準=bn, 區段=sn, 策略年化=cagr(s_), 基準年化=cagr(b_), 年化超額=cagr(s_) - cagr(b_), 月alpha年化=a * 12, t=ta, 月beta=be,
                             Dimson_beta=dimson(s_, b_), 月數=len(ms), 確定路徑超額=cagr(det.loc[lo:hi]) - cagr(b_)))
    T = pd.DataFrame(rows)
    # DSR 敏感度
    ds = []
    for n in (60, 133, 300, 802):
        ds.append({'N': n, **{f'SD {sd}': float(E.dsr(strat, n, sd ** 2 / 252)) for sd in (0.3, 0.5, 0.8)}})
    D = pd.DataFrame(ds)
    ho = T[T.區段.str.startswith('2025')].set_index('基準')
    a2, a3 = ho.loc['櫃買報酬'], ho.loc['U 等權']
    if a2.月alpha年化 <= 0 and a3.月alpha年化 <= 0: verdict = 'a：樣本外超額可由中小型風格解釋'
    elif a2.月alpha年化 > 0 and a3.月alpha年化 > 0 and a2.t >= 2 and a3.t >= 2: verdict = 'b：樣本外仍有選股超額'
    else: verdict = '無法判斷（介於 a、b 之間）'
    f = lambda x: f'{x:+.1%}'
    L = ['# M-295：主候選換基準後的超額＋DSR 試驗數敏感度\n', f'**結論（事前解讀規則）：{verdict}**\n',
         '策略＝300 路徑平均日報酬（x_dh5，滑價 0.30%）。alpha 為月報酬迴歸截距×12，t 為 Newey-West（3 期）。\n',
         '| 基準 | 區段 | 策略年化 | 基準年化 | 年化超額 | 月 alpha（年化） | t | 月 beta | Dimson beta | 確定路徑超額 |', '|' + '---|' * 10]
    for r in rows:
        L.append(f"| {r['基準']} | {r['區段']} | {f(r['策略年化'])} | {f(r['基準年化'])} | {f(r['年化超額'])} | {f(r['月alpha年化'])} | {r['t']:.2f} | {r['月beta']:.2f} | {r['Dimson_beta']:.2f} | {f(r['確定路徑超額'])} |")
    L.append('\n## DSR 敏感度（路徑平均日報酬 2005–2026-11-13）\n| N | SD 0.3 | SD 0.5 | SD 0.8 |\n|---|---|---|---|')
    for r in ds: L.append(f"| {r['N']} | {r['SD 0.3']:.3f} | {r['SD 0.5']:.3f} | {r['SD 0.8']:.3f} |")
    return dict(summary='\n'.join(L) + '\n', headline=verdict + f"；保留集 alpha：櫃買 {f(a2.月alpha年化)}（t {a2.t:.2f}）、U 等權 {f(a3.月alpha年化)}（t {a3.t:.2f}）", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
