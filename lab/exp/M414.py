# M-414：與 X 低相關的第二報酬來源（台股內）探索：C1 低波動、C2 低 PBR、C3 高殖利率、C4 月頻反轉。判準見 registry_M.md M-414。
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from panel import twdata_path

SEED, NP = 1000, 100
S0, S1 = '2007-01-01', '2015-12-31'          # 換股期起點範圍（探索）
HALF = 'odd'                                  # M-414B 改 'even'
SLIP = 0.0015


def by_valid(B, fn):
    """在每檔自身的有效交易日序列上計算（無交易日略過），結果放回原位置。"""
    C = np.asarray(B.F['CA'], np.float64); V = np.asarray(B.F['VALID'], bool); out = np.full(C.shape, np.nan)
    for j in range(C.shape[1]):
        ix = np.nonzero(V[:, j] & np.isfinite(C[:, j]))[0]
        if len(ix) < 30: continue
        out[ix, j] = fn(pd.Series(C[ix, j]))
    return out


def per_field(B, field, years):
    fs = [f for f in sorted(glob.glob(str(twdata_path() / 'staged' / 'TaiwanStockPER' / '*.parquet'))) if int(Path(f).stem) in years]
    d = pd.concat([pd.read_parquet(f, columns=['date', 'stock_id', field]) for f in fs])
    d['date'] = pd.to_datetime(d['date']); d['stock_id'] = d['stock_id'].astype(str)
    W = d.pivot_table(index='date', columns='stock_id', values=field, aggfunc='last')
    W = W.reindex(pd.DatetimeIndex(B.dates).union(W.index)).ffill(limit=5).reindex(B.dates)
    return W.reindex(columns=pd.Index(B.sid)).to_numpy(np.float64)       # 同一代碼的多個區段共用


def spec(factor, top, uni):
    S = engine.load_spec('x_dh5')
    return dict(S, name=factor, universe=uni, pool={'factor': factor, 'top_pct': top, 'min_universe': 50}, filters=[],
                costs=dict(S['costs'], slip=SLIP), paths=NP)


def period_returns(sim, rd_dates, lo, hi):
    r = pd.concat([sim.path(p, SEED, end=hi)[0] for p in range(NP)], axis=1).mean(axis=1)
    k = np.searchsorted(rd_dates.values, r.index.values, side='left') - 1          # 第 k 期：rd[k] < d ≤ rd[k+1]
    g = (1 + r).groupby(k).prod() - 1; g = g[g.index >= 0]
    g.index = rd_dates[g.index]; return g[(g.index >= lo) & (g.index <= hi)]


def stats(x):
    eq = (1 + x).cumprod(); yrs = len(x) / 12; cg = eq.iloc[-1] ** (1 / yrs) - 1; md = (eq / eq.cummax() - 1).min()
    return cg, md, cg / -md if md < 0 else np.nan


def block_boot(diff, B_=2000, L=6, seed=7):
    rng = np.random.default_rng(seed); n = len(diff); out = []
    for _ in range(B_):
        st = rng.integers(0, n, int(np.ceil(n / L))); ix = np.concatenate([(s + np.arange(L)) % n for s in st])[:n]
        out.append(np.nanmean(diff[ix]))
    out = np.array(out); return (out > 0).mean(), np.quantile(out, [0.05, 0.95])


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates)
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    half = odd if HALF == 'odd' else ~odd
    U = np.asarray(B.get('U'), bool); B._mem['U_H'] = U & half[None, :]
    yrs = range(2005, int(S1[:4]) + 1)
    B._mem['C1'] = -by_valid(B, lambda s: s.pct_change().rolling(250, min_periods=200).std().values)
    pbr = per_field(B, 'PBR', yrs); B._mem['C2'] = np.where(pbr > 0, -pbr, np.nan)
    B._mem['C3'] = per_field(B, 'dividend_yield', yrs)
    B._mem['C4'] = -by_valid(B, lambda s: s.pct_change(20).values)
    B._mem['ONE'] = np.ones((B.T, B.N))

    X = full.FullSim(dict(engine.load_spec('x_dh5'), costs=dict(engine.load_spec('x_dh5')['costs'], slip=SLIP)), B)
    rd = pd.DatetimeIndex([d[i] for i in X.rd])
    lo, hi = pd.Timestamp(S0), pd.Timestamp(S1)
    R = {'X': period_returns(X, rd, lo, hi)}
    sims = {'B': full.FullSim(spec('ONE', 1.0, 'U_H'), B)}
    for c in ('C1', 'C2', 'C3', 'C4'): sims[c] = full.FullSim(spec(c, 0.10, 'U_H'), B)
    for k, s in sims.items(): R[k] = period_returns(s, rd, lo, hi)
    tr = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), np.float64), index=d)
    k = np.searchsorted(rd.values, tr.index.values, side='left') - 1
    m = (1 + tr).groupby(k).prod() - 1; m = m[m.index >= 0]; m.index = rd[m.index]; R['M'] = m
    D = pd.DataFrame(R).dropna(); n = len(D)

    def resid(y):
        b = np.polyfit(D['M'], y, 1); return y - np.polyval(b, D['M']), b[0]
    rx, bx = resid(D['X']); worst = D['X'] <= D['X'].quantile(0.2)
    cB = stats(D['B'])
    L = [f'# M-414：與 X 低相關的第二報酬來源（{HALF} 代碼，換股期 {D.index[0].date()}～{D.index[-1].date()}，{n} 期；種子 {SEED} × {NP} 路徑；滑價 {SLIP:.2%}）\n',
         f'X 主候選：年化 {stats(D["X"])[0]:+.1%}／回撤 {stats(D["X"])[1]:.1%}／Calmar {stats(D["X"])[2]:.2f}；beta {bx:.2f}；X 最差 20% 期 {worst.sum()} 期，X 平均 {D["X"][worst].mean():+.2%}、基準 B {D["B"][worst].mean():+.2%}、大盤 {D["M"][worst].mean():+.2%}',
         f'基準 B（U∩{HALF} 全部等權）：年化 {cB[0]:+.1%}／回撤 {cB[1]:.1%}／Calmar {cB[2]:.2f}\n',
         '| 候選 | 平均檔數 | 年化 | 回撤 | Calmar | beta | 原始相關 | ①殘差相關 | X 壞期平均 | ②壞期 − B（P；90% 區間） | ③Calmar ≥ B | 50/50 Calmar（X 單獨） | 名單換手／期 | 提名 |',
         '|' + '---|' * 14]
    for c in ('C1', 'C2', 'C3', 'C4'):
        y = D[c]; ry, by = resid(y); rc = np.corrcoef(rx, ry)[0, 1]; raw = np.corrcoef(D['X'], y)[0, 1]
        diff = (y - D['B'])[worst].to_numpy(); P_, ci = block_boot(diff)
        st = stats(y); comb = stats(0.5 * D['X'] + 0.5 * y)
        s = sims[c]; ls = [set(s.lists(d.get_loc(t)).tolist()) for t in D.index]
        nn = np.mean([len(a) for a in ls]); turn = np.mean([1 - len(a & b) / max(len(b), 1) for a, b in zip(ls[:-1], ls[1:])])
        ok1, ok2, ok3 = rc <= 0.30, (diff.mean() > 0) and P_ >= 0.9, st[2] >= cB[2]
        L.append(f'| {c} | {nn:.0f} | {st[0]:+.1%} | {st[1]:.1%} | {st[2]:.2f} | {by:.2f} | {raw:.2f} | {rc:.2f}{"✓" if ok1 else "✗"} | {y[worst].mean():+.2%} | '
                 f'{diff.mean():+.2%}（{P_:.2f}；{ci[0]:+.2%}～{ci[1]:+.2%}）{"✓" if ok2 else "✗"} | {"✓" if ok3 else "✗"} | {comb[2]:.2f}（{stats(D["X"])[2]:.2f}） | {turn:.0%} | {"**提名**" if ok1 and ok2 and ok3 else "不提名"} |')
    out = LAB / 'results' / f'M414{"" if HALF == "odd" else "B"}'; out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text('\n'.join(L) + '\n', encoding='utf-8'); D.to_csv(out / 'period_returns_summary_only.txt', sep='\t', float_format='%.5f')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
