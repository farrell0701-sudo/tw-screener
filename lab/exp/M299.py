# M-299：品質股池 A40 內 5 個候選訊號的探索（奇數代碼 2008-05～2015-12）。L-118 訊號分析，探索部分。
import sys
from pathlib import Path
import numpy as np, pandas as pd, glob
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
from panel import twdata_path
import engine, full
from M298 import load_fin, snapshot

LO, HI = pd.Timestamp('2008-05-01'), pd.Timestamp('2015-12-31'); H = 60; H2 = 120; NB = 2000


def main(parity=1, confirm=False):
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); keys = np.asarray(B.keys); sid = np.asarray(B.sid).astype(str); N = len(keys)
    ind = np.array([str(x) if isinstance(x, str) else '' for x in B.P['meta']['industry'].tolist()])
    fin_ex = np.array([s[:2] in ('28', '58') or s == '6005' or (s.isdigit() and 6015 <= int(s) <= 6026) or ('金融' in i) for s, i in zip(sid, ind)])
    odd = np.array([s[-1].isdigit() and int(s[-1]) % 2 == parity for s in sid])   # 名稱沿用 odd：本次分析的半邊代碼
    sim = full.FullSim(engine.load_spec('x_dh5'), B)
    U = np.asarray(B.get('U'), bool); OA = np.asarray(B.get('OA'), np.float64); CA = np.asarray(B.get('CAff'), np.float64)
    TLD = np.asarray(B.get('TLD'), np.float64); R4 = np.asarray(B.get('R4M'), np.float64)
    p = load_fin(); g = p.groupby('security_key'); p['gmmax8'] = g['gm'].transform(lambda s: s.shift(1).rolling(8, min_periods=4).max())
    kix = {k: j for j, k in enumerate(keys)}
    RD = [i for i in sorted(sim.rd) if LO <= d[i] <= HI]
    A40 = {}; GMD = {}
    for i in RD:
        q = snapshot(p, d[i]); jj = q.index.map(kix); ok = ~pd.isna(jj); q = q[ok]; jj = np.asarray(jj[ok], int)
        m = U[i, jj] & ~fin_ex[jj] & (q.np8.to_numpy() == 8) & (q.gm.to_numpy() >= 0.4) & odd[jj]
        A40[i] = jj[m]; GMD[i] = dict(zip(jj[m], (q.gm - q.gmmax8).to_numpy()[m]))
    RD = [i for i in RD if len(A40[i])]
    mem = np.zeros((T, N), bool); rdi = np.array(RD)
    for k, i in enumerate(RD):
        e = RD[k + 1] if k + 1 < len(RD) else int(d.searchsorted(HI, side='right'))
        mem[i:e, A40[i]] = True
    # 前瞻報酬
    def fwd(h):
        R = np.full((T, N), np.nan)
        ent = OA[1:T - h]; ex = OA[1 + h:T].copy(); bad = ~(ex > 0); ex[bad] = CA[1 + h:T][bad]
        with np.errstate(all='ignore'): R[:T - 1 - h] = np.where(ent > 0, ex / ent - 1, np.nan)
        return R
    F60, F120 = fwd(H), fwd(H2)
    base = {}
    def ctx(t, F):
        m = mem[t] & np.isfinite(F[t]); v = F[t][m]
        return (v.mean(), np.percentile(v, 10), np.percentile(v, 90)) if len(v) >= 5 else None
    def events_stats(ev, label, kind='in', rest=None):
        rows = []
        for (t, j) in ev:
            c = ctx(t, F60)
            if c is None or not np.isfinite(F60[t, j]): continue
            c2 = ctx(t, F120); x2 = F120[t, j] - c2[0] if c2 and np.isfinite(F120[t, j]) else np.nan
            e0 = OA[t + 1, j]; seg = CA[t + 1:t + 1 + H, j]; mae = np.nanmin(seg) / e0 - 1 if e0 > 0 else np.nan
            rows.append((d[t].to_period('M'), F60[t, j] - c[0], F60[t, j] < c[1], F60[t, j] > c[2], x2, mae))
        if not rows: return None
        df = pd.DataFrame(rows, columns=['m', 'x', 'lo', 'hi', 'x120', 'mae'])
        mm = df.groupby('m').x.agg(['sum', 'count']); rng = np.random.default_rng(0); ms = mm.index.to_numpy()
        bs = []
        for _ in range(NB):
            s = rng.integers(0, len(ms), len(ms)); bs.append(mm['sum'].to_numpy()[s].sum() / mm['count'].to_numpy()[s].sum())
        bs = np.array(bs)
        return dict(訊號=label, 事件數=len(df), 月數=len(mm), 超額60=df.x.mean(), P大於0=(bs > 0).mean(), 左尾=df.lo.mean(), 右尾=df.hi.mean(), 超額120=df.x120.mean(), MAE=df.mae.mean())
    out = []
    # S1 月威廉翻上 −50（14 個月；0＝高點）
    HA, LA = (np.asarray(B.F[k], np.float64) for k in ('HA', 'LA')); V = np.asarray(B.F['VALID'], bool)
    per = d.to_period('M'); mi = pd.Index(per).unique()
    Hm = pd.DataFrame(np.where(V, HA, np.nan)).groupby(per.values).max(); Lm = pd.DataFrame(np.where(V, LA, np.nan)).groupby(per.values).min()
    Cm = pd.DataFrame(np.where(V, np.asarray(B.F['CA'], np.float64), np.nan)).groupby(per.values).last()
    H14 = Hm.rolling(14, min_periods=14).max(); L14 = Lm.rolling(14, min_periods=14).min()
    WRm = ((H14 - Cm) / (H14 - L14) * 100).to_numpy(); last = pd.Series(np.arange(T), index=per).groupby(level=0).max().reindex(Hm.index).to_numpy()
    ev1 = []
    for k in range(1, len(Hm)):
        t = last[k]
        if not (LO <= d[t] <= HI): continue
        js = np.nonzero(mem[t] & (WRm[k - 1] >= 50) & (WRm[k] < 50))[0]; ev1 += [(t, j) for j in js]
    out.append(events_stats(ev1, 'S1 月威廉翻上 −50'))
    # S2 週 T_ld 轉正
    wk = d.to_period('W'); wl = pd.Series(np.arange(T), index=wk).groupby(level=0).max().to_numpy(); ev2 = []
    for a, b in zip(wl[:-1], wl[1:]):
        if not (LO <= d[b] <= HI): continue
        js = np.nonzero(mem[b] & (TLD[a] <= 0) & (TLD[b] > 0))[0]; ev2 += [(b, j) for j in js]
    out.append(events_stats(ev2, 'S2 週 T_ld 轉正'))
    # S3 營收排序前三分之一（對照其餘）
    e3, r3 = [], []
    for i in RD:
        js = A40[i]; v = R4[i, js]; ok = np.isfinite(v)
        if ok.sum() < 6: continue
        js, v = js[ok], v[ok]; cut = np.quantile(v, 2 / 3); e3 += [(i, j) for j in js[v >= cut]]; r3 += [(i, j) for j in js[v < cut]]
    out.append(events_stats(e3, 'S3 營收排序前 1/3')); out.append(events_stats(r3, '（對照）S3 其餘 2/3'))
    # S4 毛利率大跌剔除
    e4, r4 = [], []
    for i in RD:
        g_ = GMD[i]; js = np.array([j for j in g_ if np.isfinite(g_[j])])
        if len(js) < 10: continue
        v = np.array([g_[j] for j in js]); cut = np.quantile(v, 0.2); e4 += [(i, j) for j in js[v <= cut]]; r4 += [(i, j) for j in js[v > cut]]
    out.append(events_stats(e4, 'S4 毛利率大跌（剔除組）')); out.append(events_stats(r4, '（對照）S4 其餘'))
    # S5 本益比極端貴剔除
    fs = sorted(glob.glob(str(twdata_path() / 'staged' / 'TaiwanStockPER' / '*.parquet')))
    pe = pd.concat([pd.read_parquet(f, columns=['date', 'stock_id', 'PER']) for f in fs if int(Path(f).stem) <= 2016])
    pe['date'] = pd.to_datetime(pe.date); sidix = {}
    for j, s in enumerate(sid):
        if odd[j]: sidix.setdefault(s, j)
    pe = pe[pe.stock_id.isin(sidix)]; PE = pe.pivot_table(index='date', columns='stock_id', values='PER', aggfunc='last').reindex(d)
    PE = PE.where(PE > 0); e5, r5 = [], []
    for i in RD:
        for j in A40[i]:
            s = sid[j]
            if s not in PE.columns: continue
            h = PE[s].iloc[max(0, i - 1250):i + 1].dropna()
            if len(h) < 750 or not np.isfinite(PE[s].iloc[i]): continue
            (e5 if (h < PE[s].iloc[i]).mean() >= 0.9 else r5).append((i, j))
    out.append(events_stats(e5, 'S5 本益比 ≥ 自身 90 百分位（剔除組）')); out.append(events_stats(r5, '（對照）S5 其餘'))
    T_ = pd.DataFrame([o for o in out if o])
    def nom(r):
        n = r['訊號']
        if n.startswith('（'): return ''
        if confirm:
            if n[:2] in ('S2', 'S3'): return '確認通過' if (r['超額60'] >= 0.005 and r['P大於0'] >= 0.7 and r['左尾'] <= 0.12) else '確認失敗'
            if n[:2] == 'S1': return '（不測）'
        elif n[:2] in ('S1', 'S2', 'S3'): return '提名' if (r['超額60'] >= 0.01 and r['P大於0'] >= 0.8 and r['左尾'] <= 0.12 and r['事件數'] >= 100) else '不提名'
        rest = T_[T_['訊號'] == f'（對照）{n[:2]} 其餘'].iloc[0] if n[:2] == 'S5' else T_[T_['訊號'].str.startswith(f'（對照）{n[:2]}')].iloc[0]
        okk = (r['超額60'] <= -0.005 and (1 - r['P大於0']) >= 0.7 and r['左尾'] > rest['左尾']) if confirm else (r['超額60'] <= -0.01 and (1 - r['P大於0']) >= 0.8 and r['左尾'] > rest['左尾'])
        cut = '；會切右尾' if r['右尾'] - rest['右尾'] >= 0.03 else ''
        return (('確認通過' if okk else '確認失敗') if confirm else ('提名' if okk else '不提名')) + cut
    T_['判定'] = T_.apply(nom, axis=1)
    L = ['# M-299：品質股池 A40 內 5 個訊號（探索：奇數代碼 2008-05～2015-12）\n', '超額＝個股 60 日報酬 − 同日 A40 同半邊代碼成員平均；尾率基準各 10%；P＝按月份群集 bootstrap P(平均 > 0)。\n',
         '| 訊號 | 事件數 | 月數 | 60 日超額 | P(>0) | 左尾 | 右尾 | 120 日超額 | 平均 MAE | 判定 |', '|' + '---|' * 10]
    for r in T_.itertuples(index=False):
        L.append(f"| {r.訊號} | {r.事件數} | {r.月數} | {r.超額60:+.2%} | {r.P大於0:.2f} | {r.左尾:.1%} | {r.右尾:.1%} | {r.超額120:+.2%} | {r.MAE:.1%} | {r.判定} |")
    if confirm:
        T_ = T_[~T_['訊號'].str.startswith('S1')]
        ok_ = [r.訊號 for r in T_.itertuples() if r.判定.startswith('確認通過')]; bad = [r.訊號 for r in T_.itertuples() if r.判定.startswith('確認失敗')]
        head = '確認通過：' + ('、'.join(ok_) or '無') + '；確認失敗：' + ('、'.join(bad) or '無')
        L[0] = '# M-299B：品質股池 A40 內訊號確認（偶數代碼 2008-05～2015-12，只測一次）\n'
        L = L[:4] + [x for x in L[4:] if not x.startswith('| S1')]
        L.insert(1, f'**{head}**\n')
    else:
        noms = [r.訊號 for r in T_.itertuples() if r.判定.startswith('提名')]
        head = ('探索提名：' + '、'.join(noms)) if noms else '探索無提名'
        L.insert(1, f'**{head}（細化後於偶數代碼確認，記為 M-299B）**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
