"""O-216：16 種基本結構搬到 15 分 K（使用者 2026-12-31：「往 15 分 K 發展，確保樣本數夠多」；結構定義沿用 O-214，不改）
【執行前覆盤，寫於看任何 15 分 K 報酬之前】
反證：樣本變多但每筆幅度變小、成本固定；若方向感（IC）不變，毛夏普會變大、成本負擔加倍。O-201：日內 30 分突破毛夏普 1.44 → 淨 0.14；O-209 前 15 分拉回 21 格全負。
資料：主＝全日盤 2017-05-15～2020-12-31（一天 76 根：夜 56、日 20）；重現＝日盤 2011～2016（一天 20 根）。2021 年起不讀。
定義：同 O-214；「同一個小時」→「同一個 15 分鐘時段」；「一天」「五日」換成當天根數；同結構 5 根內只算第一次。5MA 仍用日線、前一日收盤。
量尺：下一分鐘開盤 → 第 5 根（75 分鐘）與第 20 根（5 小時，等於 60 分 K 的 5 根）收盤，兩個都算主要。
對照：同方向、同色、振幅（÷同時段中位）差 ±25%、同日夜、前後 120 個交易日、時段差 ≤4 根（一小時內；15 分 K 開盤與盤中差很多，所以加這條）、不是這個結構。
標準（同 O-214）：A 16×2＝32 格、B 順逆 64 格：①z > 該表運氣 95% ②前後半皆正 ③2011～2016 為正 ④差 ≥0.05%（付得起約 0.04% 成本）。C 順勢−逆勢區間 >0 且兩段同向。
另報：①過、但付不起成本的格子（只當觀察）；報酬寬度與成本比。
事前預期：A 過 7%、B 過 10%；①過但④不過 25%；15 分 K 抱 5 根的標準差約 0.27%（60 分 K 0.54% 的一半）。"""
import numpy as np, pandas as pd, sys
from txf_h1_shapes import data, shapes, slot; from txf_h1_engulf import prep, mirror; from txf_h1_shapes_run import zz, luck
HZ = (1, 5, 20); DROP = '09 跳空回補'; DN = 56
def events(w, day):
    D0 = data(w, 15); dy = D0['days']; wkd = pd.Series(dy).dt.to_period('W').astype(str).to_numpy(); out = []; info = {}
    for side in ('多', '空'):
        D = prep(dict(D0) if side == '多' else mirror(D0)); C, H, L, O, b, bd = (D[k] for k in ('C', 'H', 'L', 'O', 'b', 'bd')); n = len(C); p0 = np.r_[D['M'][0][D['be'][:-1] + 1], np.nan]; R = {h: np.r_[(C[h:] - p0[:-h]) / np.abs(p0[:-h]) * 100, np.full(h, np.nan)] for h in HZ}
        last = pd.Series(C).groupby(bd).last(); m = last.rolling(5).mean(); z = (last > m).astype(float); z[m.isna()] = np.nan; st = z.shift(1).reindex(bd).to_numpy(); sz = (H - L) / slot(H - L, b, .5); col = C > O; dn = b >= DN; ok = D['ok'] & np.isfinite(sz) & (sz > 0) & np.isfinite(R[20]) & np.isfinite(st); ok[:63 * day] = False; SH = shapes(D, D0['V'], day, DN); first = np.searchsorted(bd, np.arange(bd[-1] + 2)); raw = np.abs(p0) / D['f'][np.r_[D['be'][:-1] + 1, D['be'][-1]]]
        if side == '多': info = {h: float(np.nanstd(R[h][ok])) for h in HZ}; info['成本'] = float(np.nanmean(3.6 / raw[ok] + 4e-5) * 100); info['根數'] = n
        for nm, T in SH.items():
            if nm == DROP: continue
            isin = np.zeros(n, bool); isin[T] = True; good = ok & ~isin
            for t in T[ok[T]]:
                a, e = first[max(0, bd[t] - 120)], first[min(bd[-1] + 1, bd[t] + 121)]; s = slice(a, e); c = np.nonzero(good[s] & (col[s] == col[t]) & (dn[s] == dn[t]) & (np.abs(b[s] - b[t]) <= 4) & (np.abs(sz[s] / sz[t] - 1) <= .25))[0] + a; c = c[np.abs(c - t) > 5]; c2 = c[st[c] == st[t]]; r = [nm, side, t, wkd[bd[t]], dy[bd[t]].year, '順勢' if st[t] == 1 else '逆勢', len(c), 3.6 / raw[t] * 100 + .004]
                for h in HZ: r += [R[h][t], R[h][t] - R[h][c].mean() if len(c) >= 10 else np.nan, R[h][t] - R[h][c2].mean() if len(c2) >= 10 else np.nan]
                out.append(r)
    E = pd.DataFrame(out, columns=['shape', 'side', 't', 'wk', 'yr', '順逆', 'nc', 'cost'] + [f'{q}{h}' for h in HZ for q in 'rde']); print(w, '根數', info['根數'], '；標準差% ', {h: round(info[h], 3) for h in HZ}, '；平均成本 %.3f%%＝抱 5 根標準差的 %.0f%%、抱 20 根的 %.0f%%' % (info['成本'], info['成本'] / info[5] * 100, info['成本'] / info[20] * 100), '；事件', len(E), '、對照中位', int(E.nc.median()), '、不足 10', int((E.nc < 10).sum())); return E
def long(E, q, keys): return pd.concat([E[keys + ['wk', 'yr', 'side', 't', 'cost', f'r{h}']].rename(columns={f'r{h}': 'r'}).assign(v=E[f'{q}{h}'], 抱=h) for h in (5, 20)]).dropna(subset=['v'])
def table(X, keys, cut):
    r = []
    for k, g in X.groupby(keys): m, se, z = zz(g.v.to_numpy(), g.wk.to_numpy()); a = g.yr < cut; r.append((*k, len(g), g.r.mean(), m, m - 1.96 * se, m + 1.96 * se, z, g.v[a].mean(), g.v[~a].mean(), (g.r - g.cost).mean()))
    return pd.DataFrame(r, columns=keys + ['次', '原始', '差', '低', '高', 'z', '前半', '後半', '扣成本'])
if __name__ == '__main__':
    pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 220); pd.set_option('display.max_rows', 200); E, F = events('all', 76), events('day', 20); E.to_pickle('../../cache/m15_all.pkl'); F.to_pickle('../../cache/m15_day.pkl')
    for nm, q, ks in (('A 主表', 'd', ['shape', '抱']), ('B 順逆', 'e', ['shape', '順逆', '抱'])):
        X, Y = long(E, q, ks[:-1]), long(F, q, ks[:-1]); a, b = table(X, ks, 2019), table(Y, ks, 2014); X['c'] = X[ks].astype(str).agg('|'.join, axis=1); u, md, Z = luck(X.rename(columns={'v': 'd_'}), 'd_', ['c']); a = a.merge(b[ks + ['差', 'z', '扣成本']].rename(columns={'差': '11-16差', 'z': '11-16z', '扣成本': '11-16扣成本'}), on=ks, how='left'); o1 = a.z > u; o2 = (a.前半 > 0) & (a.後半 > 0); o3 = a['11-16差'] > 0; o4 = a.差 >= .05
        print(f'\n{nm}（{len(a)} 格）；運氣最大 z：中位 {md:.2f}、95% {u:.2f}；實際最大 {a.z.max():.2f}（p {(Z >= a.z.max()).mean():.3f}）、最小 {a.z.min():.2f}'); print(a.sort_values('z', ascending=False).head(14 if q == 'e' else 32).round(3).to_string(index=False)); 
        if q == 'e': print('…最差 6 格'); print(a.sort_values('z').head(6).round(3).to_string(index=False))
        print('四條全過：', a[o1 & o2 & o3 & o4][ks].values.tolist() or '無', '｜①②③過、付不起成本：', a[o1 & o2 & o3 & ~o4][ks].values.tolist() or '無', '｜差 ≥0.05 的格數', int(o4.sum()))
    print('\nC 順勢−逆勢（全部結構去重複）'); rng = np.random.default_rng(216)
    for nm, G in (('17-20', E), ('11-16', F)):
        for h in (5, 20): X = G.dropna(subset=[f'e{h}']).groupby(['side', 't']).agg(e=(f'e{h}', 'mean'), r=(f'r{h}', 'mean'), k=('順逆', 'first'), wk=('wk', 'first')).reset_index(); W, c = np.unique(X.wk, return_inverse=True); g = (X.k == '順勢').to_numpy(); B = lambda v, m: np.bincount(c, v * m, len(W)); K = rng.integers(0, len(W), (2000, len(W))); one = np.ones(len(X)); d = B(X.e, g)[K].sum(1) / B(one, g)[K].sum(1) - B(X.e, ~g)[K].sum(1) / B(one, ~g)[K].sum(1); print(f' {nm} 抱{h}：順 {g.sum()} 次 {X.e[g].mean():+.4f}、逆 {(~g).sum()} 次 {X.e[~g].mean():+.4f}、差 {X.e[g].mean() - X.e[~g].mean():+.4f}（{np.quantile(d, .025):+.4f}～{np.quantile(d, .975):+.4f}）')
    i = E[(E['shape'] == '14 盤整突破') & (E.side == '多')].iloc[7]; D = data('all', 15); t = int(i.t); f = D['f'][D['bs'][t]]; print('\n抽查 盤整突破 多', str(D['ts'][D['bs'][t]])[:16], [round(float(D[k][t] / f)) for k in 'OHLC'], '前 76 根最高', round(float(D['H'][t - 76:t].max() / f)), '最低', round(float(D['L'][t - 76:t].min() / f)), '進', str(D['ts'][D['be'][t] + 1])[:16], '抱5', round(float(i.r5), 3), '手算', round(float(D['C'][t + 5] / D['M'][0][D['be'][t] + 1] - 1) * 100, 3), '出 K 棒起', str(D['ts'][D['bs'][t + 5]])[:16])
