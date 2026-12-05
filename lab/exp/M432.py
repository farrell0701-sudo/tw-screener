# M-432：候選（台指期 60MA 多空／只空、0050、大型股動能、大型股營收事件）在 X 壞期與 V4.1 壞期的表現。判準見 registry_M.md M-432。
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from panel import twdata_path
from M426 import episodes
from M414 import by_valid

END = pd.Timestamp('2024-11-24'); START = pd.Timestamp('2005-01-01'); SEED, NP = 1000, 100; FUT_COST = 0.0005


def wide(B, ds, field, years):
    fs = [f for f in sorted(glob.glob(str(twdata_path() / 'staged' / ds / '*.parquet'))) if int(Path(f).stem) in years]
    d = pd.concat([pd.read_parquet(f, columns=['date', 'stock_id', field]) for f in fs])
    d['date'] = pd.to_datetime(d['date']); d['stock_id'] = d['stock_id'].astype(str)
    W = d.pivot_table(index='date', columns='stock_id', values=field, aggfunc='last')
    W = W.reindex(pd.DatetimeIndex(B.dates).union(W.index)).ffill(limit=5).reindex(B.dates)
    return W.reindex(columns=pd.Index(B.sid)).to_numpy(np.float64)


def topn_mask(U, mv, n):
    v = np.where(U & np.isfinite(mv), mv, -np.inf); out = np.zeros_like(U)
    for t in range(U.shape[0]):
        k = np.isfinite(v[t]).sum() if np.isfinite(v[t]).any() else 0
        if k == 0: continue
        ix = np.argsort(-v[t])[:n]; ix = ix[np.isfinite(v[t, ix])]; out[t, ix] = True
    return out


def stock_sleeve(B, S, end):
    sim = full.FullSim(S, B); return E.path_mean(sim.run(NP, seed_base=SEED, end=str(end.date()))['paths'])


def stats(r):
    e = (1 + r).cumprod(); y = len(r) / 252; cg = e.iloc[-1] ** (1 / y) - 1; md = (e / e.cummax() - 1).min()
    return cg, md, cg / -md


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); dd = d[(d >= START) & (d <= END)]
    years = range(2004, 2025)
    U = np.asarray(B.get('U'), bool); mv = wide(B, 'TaiwanStockMarketValue', 'market_value', years)
    B._mem['U_CAP50'] = topn_mask(U, mv, 50); B._mem['U_CAP100'] = topn_mask(U, mv, 100)
    B._mem['R126'] = by_valid(B, lambda s: s.pct_change(126).values)
    X0 = engine.load_spec('x_dh5')
    R = {}
    R['X'] = stock_sleeve(B, X0, END)
    z = np.load(LAB / 'results' / 'L163' / 'series.npz', allow_pickle=True)
    R['V4.1'] = pd.Series(z['values'][:, list(z['names']).index('V_A')], index=pd.to_datetime(z['dates'], unit='D')).astype(float)
    tr = B.P['index']['TAIEX_TR'].reindex(d).ffill(); trr = tr.pct_change()
    sig = (tr > tr.rolling(60).mean()).shift(1)                     # 前一日訊號
    for nm, pos in (('T1', np.where(sig, 1.0, -1.0)), ('T1b', np.where(sig, 0.0, -1.0))):
        p = pd.Series(pos, index=d); p[sig.isna()] = 0.0
        R[nm] = p * trr - p.diff().abs().fillna(0) * FUT_COST
    px = pd.concat([pd.read_parquet(f, columns=['stock_id', 'date', 'close', 'af']).query("stock_id == '0050'")
                    for f in sorted(glob.glob(str(twdata_path() / 'derived' / 'price_adj' / '*.parquet')))])
    px['date'] = pd.to_datetime(px['date']); a = (px.set_index('date')['close'] * px.set_index('date')['af']).sort_index()
    R['E'] = a.pct_change().reindex(d)
    R['L1'] = stock_sleeve(B, dict(X0, name='L1', universe='U_CAP50', pool={'factor': 'R126', 'top_pct': 0.2, 'min_universe': 10}, filters=[]), END)
    R['L2'] = stock_sleeve(B, dict(X0, name='L2', universe='U_CAP100', pool=dict(X0['pool'], min_universe=10)), END)
    D = pd.DataFrame({k: v.reindex(dd) for k, v in R.items()}).fillna(0.0)

    cands = ['T1', 'T1b', 'E', 'L1', 'L2']
    L = [f'# M-432：候選在 X 主候選／V4.1 壞期的表現（{dd[0].date()}～{dd[-1].date()}；X 種子 {SEED} × {NP} 路徑；壞期以截到 2024-11-24 的序列找 ≥10% 回檔段）\n']
    agg = {}
    for who in ('X', 'V4.1'):
        ep, _ = episodes(D[who]); rows = []
        for s, t, rcv, m in ep:
            t = t if t <= END else END; seg = D.loc[s:t].iloc[1:]
            rows.append([s, t, m] + [(1 + seg[c]).prod() - 1 for c in ['X', 'V4.1'] + cands] + [(1 + trr.reindex(seg.index)).prod() - 1])
        T = pd.DataFrame(rows, columns=['前高', '谷底', '深度', 'X', 'V4.1'] + cands + ['大盤']); agg[who] = T
        L.append(f'\n## {who} 壞期（{len(T)} 段；前高→谷底報酬）\n| 前高 | 谷底 | 深度 | X | V4.1 | 大盤 | ' + ' | '.join(cands) + ' |\n|' + '---|' * (6 + len(cands)))
        for _, r in T.iterrows():
            L.append(f"| {r['前高']:%Y-%m-%d} | {r['谷底']:%Y-%m-%d} | {r['深度']:.1%} | {r['X']:+.1%} | {r['V4.1']:+.1%} | {r['大盤']:+.1%} | " + ' | '.join(f'{r[c]:+.1%}' for c in cands) + ' |')
    L.append('\n## 彙總\n| 候選 | X 壞期 平均／中位數／不虧段數 | V4.1 壞期 平均／中位數／不虧段數 | 全期 年化／回撤／Calmar | 與 X 月相關 | 與 V4.1 月相關 | X＋候選 50/50 Calmar |\n|---|---|---|---|---|---|---|')
    M = (1 + D).resample('ME').prod() - 1
    sx = stats(D['X'])
    for c in ['X', 'V4.1'] + cands:
        a1, a2 = agg['X'][c], agg['V4.1'][c]; st = stats(D[c])
        comb = stats(0.5 * D['X'] + 0.5 * D[c]) if c != 'X' else sx
        L.append(f'| {c} | {a1.mean():+.1%}／{a1.median():+.1%}／{(a1 >= 0).sum()}/{len(a1)} | {a2.mean():+.1%}／{a2.median():+.1%}／{(a2 >= 0).sum()}/{len(a2)} | '
                 f'{st[0]:+.1%}／{st[1]:.1%}／{st[2]:.2f} | {M["X"].corr(M[c]):.2f} | {M["V4.1"].corr(M[c]):.2f} | {comb[2]:.2f} |')
    L.append('\n（50/50 為日報酬各半近似每日再平衡，非登記所寫每月再平衡；兩者差異小，僅供排序。期貨未計保證金現金利息。）')
    return dict(summary='\n'.join(L) + '\n', headline='候選在 X／V4.1 壞期的表現', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
