"""O-214：小時 K 16 種基本結構總表＋日線 5MA 多空＋多空單分時期（使用者 2026-12-31 同意定義；5MA 與分時期為使用者加入）
【執行前覆盤，寫於看任何報酬之前】
查舊：O-213 吞噬（同週期）不勝隨機；O-205 反轉 K 沒延續；O-200 台指期 5 日略反轉；O-213 60MA 上下差別很小；M-463 日線多空不勝隨機。
資料：主＝TX 全日盤 2017-05-15～2020-12-31；重現＝TX 日盤 2011～2016。2021 年起不讀。結構定義見 txf_h1_shapes.py（只數過次數）；同結構 5 根內只算第一次。
量尺：最後一根收完的下一分鐘開盤 → 之後第 5 根收盤（主）、第 1、19 根（副）；依方向調整（空單上下顛倒）；不設停損停利、不扣成本。
對照：同方向、最後一根同顏色、振幅（÷同小時前 60 次中位振幅）差 ±25% 內、同為日盤／夜盤、前後 120 個交易日、不是這個結構的 K 棒；每個事件減掉自己對照池的平均＝d。
5MA 多空（使用者）：前一個交易日收盤 vs 該日為止的 5 日均線（夜盤屬下一個交易日，15:00 時前一日 13:45 已收完 → 無前視）。順勢＝多單在上、空單在下；逆勢＝相反。分順逆時，對照池也限同一多空狀態。
運氣範圍：以週為單位隨機翻正負（所有結構同一週一起翻，保留重疊），2,000 次；取各格 z（平均÷週群聚標準誤）的最大值 95 百分位。
標準：A 主表 16 格（多空合併、5 根）：①z > 16 格運氣 95% ②前後半（2019-01-01）皆正 ③日盤 2011～2016 為正 ④d ≥ 0.05%。B 順逆表 32 格：同四條，運氣範圍以 32 格計。C「順勢比逆勢好」：全部結構去重複合併，順勢 d − 逆勢 d 的 95% 區間 >0 且兩段資料同方向。
描述（不設標準、不得據以提名）：多空分開、分年、第 1 與 19 根。檢查 2 個（只看 C）：改用即時價（現價 vs 前 4 日收盤＋現價）、20MA。
事前預期：A 至少一格過 15%；B 至少一格過 12%；C 成立 15%（5 日略反轉，可能逆勢較好）；空單原始報酬整體為負、多單為正，扣對照後兩者都約 0。"""
import numpy as np, pandas as pd
from txf_h1_shapes import data, shapes, slot
from txf_h1_engulf import prep, mirror
rng = np.random.default_rng(214); HZ = (1, 5, 19); DROP = '09 跳空回補'
def events(w, day):
    D0 = data(w); dy = D0['days']; wkd = pd.Series(dy).dt.to_period('W').astype(str).to_numpy(); out = []; A = {}
    for side in ('多', '空'):
        D = prep(dict(D0) if side == '多' else mirror(D0)); C, H, L, O, b, bd = (D[k] for k in ('C', 'H', 'L', 'O', 'b', 'bd')); n = len(C); op = D['M'][0]; p0 = np.r_[op[D['be'][:-1] + 1], np.nan]; R = {h: np.r_[(C[h:] - p0[:-h]) / np.abs(p0[:-h]) * 100, np.full(h, np.nan)] for h in HZ}
        last = pd.Series(C).groupby(bd).last(); st = {}
        for k in (5, 20): z = (last > last.rolling(k).mean()).astype(float); z[last.rolling(k).mean().isna()] = np.nan; st[k] = z.shift(1).reindex(bd).to_numpy()
        lv = last.to_numpy(); s4 = pd.Series(lv).rolling(4).sum().shift(1).to_numpy()[bd]; st['即時'] = np.where(np.isnan(s4), np.nan, (C > (s4 + C) / 5).astype(float))
        sz = (H - L) / slot(H - L, b, .5); col = C > O; dn = b >= 14; ok = D['ok'] & np.isfinite(sz) & np.isfinite(R[19]); ok[:63 * day] = False; SH = shapes(D, D0['V'], day); idx = {}
        for h in HZ: A[side, h] = float(np.nanmean(R[h][ok]))
        def ctrl(t, isin, key=None):
            c = ok & ~isin & (col == col[t]) & (dn == dn[t]) & (np.abs(bd - bd[t]) <= 120) & (np.abs(sz / sz[t] - 1) <= .25) & (np.abs(np.arange(n) - t) > 5)
            if key is not None: c &= st[key] == st[key][t]
            return np.nonzero(c)[0]
        for nm, T in SH.items():
            if nm == DROP: continue
            isin = np.zeros(n, bool); isin[T] = True
            for t in T[ok[T]]:
                r = dict(shape=nm, side=side, t=t, day=bd[t], wk=wkd[bd[t]], yr=dy[bd[t]].year); c = ctrl(t, isin); r['nc'] = len(c)
                for h in HZ: r[f'r{h}'] = R[h][t]; r[f'd{h}'] = R[h][t] - R[h][c].mean() if len(c) >= 10 else np.nan
                for k in (5, 20, '即時'):
                    r[f's{k}'] = st[k][t]; c2 = ctrl(t, isin, k) if not np.isnan(st[k][t]) else []; r[f'e{k}'] = R[5][t] - R[5][c2].mean() if len(c2) >= 10 else np.nan; 
                    if k == 5: r['c5'] = R[5][c2].mean() if len(c2) >= 10 else np.nan
                out.append(r)
    E = pd.DataFrame(out); E.attrs = dict(base=A); px = pd.Series(D0['C']).groupby(D0['bd']).last(); yy = dy.year.to_numpy()[px.index]; print('對照池中位', int(E.nc.median()), '；不足 10 檔', int((E.nc < 10).sum()), '；任一根依方向 5 根平均 多', round(A['多', 5], 4), '空', round(A['空', 5], 4), '；各年期貨報酬%', {int(y): round(float(px[yy == y].iloc[-1] / px[yy == y].iloc[0] - 1) * 100, 1) for y in np.unique(yy)}); return E
def zz(v, w):   # 週群聚標準誤
    m = v.mean(); g = pd.Series(v - m).groupby(w).sum(); se = np.sqrt((g ** 2).sum()) / len(v); return m, se, m / se
def luck(E, col, keys, B=2000):
    X = E[np.isfinite(E[col])]; g = X.groupby(keys + ['wk'])[col].agg(['sum', 'count']).reset_index(); wks = X.wk.unique(); wi = {k: i for i, k in enumerate(wks)}; lab = g.groupby(keys).ngroup().to_numpy(); G = lab.max() + 1; M = np.zeros((G, len(wks))); M[lab, g.wk.map(wi)] = g['sum']; se = np.sqrt((M ** 2).sum(1)); s = rng.choice([-1., 1.], (B, len(wks))); Z = s @ M.T / se; return np.quantile(Z.max(1), .95), np.quantile(Z.max(1), .5), Z.max(1)
def table(E, col, keys, cut):
    r = []
    for k, g in E[np.isfinite(E[col])].groupby(keys): m, se, z = zz(g[col].to_numpy(), g.wk.to_numpy()); a = g.yr < cut; r.append((*(k if isinstance(k, tuple) else (k,)), len(g), g.r5.mean(), m, m - 1.96 * se, m + 1.96 * se, z, g[col][a].mean(), g[col][~a].mean()))
    return pd.DataFrame(r, columns=keys + ['次', '原始5根', '差', '低', '高', 'z', '前半', '後半'])
def contrast(E, k):
    X = E[np.isfinite(E[f'e{k}'])].groupby(['side', 't']).agg(e=(f'e{k}', 'mean'), r=('r5', 'mean'), s=(f's{k}', 'first'), wk=('wk', 'first')).reset_index(); W, c = np.unique(X.wk, return_inverse=True); u = X.s.to_numpy() == 1; e, r = X.e.to_numpy(), X.r.to_numpy(); f = lambda v, m: np.bincount(c, v * m, len(W)); K = rng.integers(0, len(W), (2000, len(W))); q = lambda v: (f(v, u)[K].sum(1) / f(np.ones(len(v)), u)[K].sum(1) - f(v, ~u)[K].sum(1) / f(np.ones(len(v)), ~u)[K].sum(1)); B1, B2 = q(e), q(r)
    return f'順勢 {u.sum()} 次 原始 {r[u].mean():+.4f} 差 {e[u].mean():+.4f}｜逆勢 {(~u).sum()} 次 原始 {r[~u].mean():+.4f} 差 {e[~u].mean():+.4f}｜順−逆 扣對照 {e[u].mean() - e[~u].mean():+.4f}（{np.quantile(B1, .025):+.4f}～{np.quantile(B1, .975):+.4f}）；原始 {r[u].mean() - r[~u].mean():+.4f}（{np.quantile(B2, .025):+.4f}～{np.quantile(B2, .975):+.4f}）'
if __name__ == '__main__':
    pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 220); pd.set_option('display.max_rows', 200); print('主：全日盤 2017-05～2020'); E = events('all', 19); print('重現：日盤 2011～2016'); F = events('day', 5); E['順逆'] = np.where(E.s5 == 1, '順勢', '逆勢'); F['順逆'] = np.where(F.s5 == 1, '順勢', '逆勢')
    a, b = table(E, 'd5', ['shape'], 2019), table(F, 'd5', ['shape'], 2014); a['11-16差'] = a['shape'].map(b.set_index('shape')['差']); a['11-16z'] = a['shape'].map(b.set_index('shape')['z']); a = a.assign(**{f'差{h}根': a['shape'].map(E.groupby('shape')[f'd{h}'].mean()) for h in (1, 19)}); q, md, Z = luck(E, 'd5', ['shape']); print(f'\nA 主表（5 根，減對照，%）；16 格運氣最大 z：中位 {md:.2f}、95% {q:.2f}；實際最大 {a.z.max():.2f}（p {(Z >= a.z.max()).mean():.2f}）、最小 {a.z.min():.2f}'); print(a.sort_values('z', ascending=False).round(3).to_string(index=False)); ok = (a.z > q) & (a.前半 > 0) & (a.後半 > 0) & (a['11-16差'] > 0) & (a.差 >= .05); print('A 過關：', list(a['shape'][ok]) or '無')
    a, b = table(E, 'e5', ['shape', '順逆'], 2019), table(F, 'e5', ['shape', '順逆'], 2014); b = b.set_index(['shape', '順逆']); a['11-16差'] = [b['差'].get((s, k), np.nan) for s, k in zip(a['shape'], a.順逆)]; q, md, Z = luck(E, 'e5', ['shape', '順逆']); print(f'\nB 順勢／逆勢（日線 5MA，對照同狀態）；32 格運氣最大 z：中位 {md:.2f}、95% {q:.2f}；實際最大 {a.z.max():.2f}（p {(Z >= a.z.max()).mean():.2f}）、最小 {a.z.min():.2f}'); print(a.sort_values('z', ascending=False).round(3).to_string(index=False)); ok = (a.z > q) & (a.前半 > 0) & (a.後半 > 0) & (a['11-16差'] > 0) & (a.差 >= .05); print('B 過關：', [f'{s} {k}' for s, k in zip(a['shape'][ok], a.順逆[ok])] or '無')
    print('\nC 順勢 vs 逆勢（全部結構去重複）'); 
    for k, nm in ((5, '5MA 前一日收盤（主）'), ('即時', '5MA 即時價'), (20, '20MA 前一日收盤')): print(f' {nm}\n   17-20 {contrast(E, k)}\n   11-16 {contrast(F, k)}')
    print('\n描述：多空單 × 順逆 × 年（全部結構去重複；原始 5 根報酬%／減同狀態對照%／次數）')
    for nm, X in (('17-20', E), ('11-16', F)):
        U = X[np.isfinite(X.e5)].groupby(['side', 't']).agg(r=('r5', 'mean'), e=('e5', 'mean'), yr=('yr', 'first'), k=('順逆', 'first')).reset_index(); U['g'] = U.side + U.k; P = U.pivot_table(index='yr', columns='g', values=['r', 'e'], aggfunc='mean', margins=True, margins_name='全部').round(3); N = U.pivot_table(index='yr', columns='g', values='r', aggfunc='count'); print(nm); print(pd.concat([P['r'].add_prefix('原始 '), P['e'].add_prefix('差 ')], axis=1).to_string()); print('次數', N.sum().to_dict())
        V = X[np.isfinite(X.d5)].groupby(['side', 't']).agg(r=('r5', 'mean'), d=('d5', 'mean'), yr=('yr', 'first')).reset_index(); print(V.pivot_table(index='yr', columns='side', values=['r', 'd'], aggfunc='mean', margins=True, margins_name='全部').round(3).to_string())
    print('\n描述：各結構多空分開（5 根減對照%，17-20｜11-16｜17-20 正的年數）'); G = lambda X: X.groupby(['shape', 'side']).d5.mean().unstack().round(3); Yp = E.groupby(['shape', 'side', 'yr']).d5.mean().gt(0).groupby(level=[0, 1]).sum().unstack(); print(pd.concat([G(E).add_prefix('17-20 '), E.groupby(['shape', 'side']).r5.mean().unstack().round(3).add_prefix('原始 '), G(F).add_prefix('11-16 '), Yp.add_prefix('正年數 ')], axis=1).to_string())
    i = E[(E['shape'] == '07 掃前日低收回') & (E.side == '多')].iloc[5]; D = data('all'); t = int(i.t); f = D['f'][D['bs'][t]]; print('\n抽查 掃前日低收回 多', str(D['ts'][D['bs'][t]])[:16], [round(float(D[k][t] / f)) for k in 'OHLC'], '前19根最低', round(float(D['L'][t - 19:t].min() / f)), '進', str(D['ts'][D['be'][t] + 1])[:16], '5根報酬', round(float(i.r5), 3), '手算', round(float(D['C'][t + 5] / D['M'][0][D['be'][t] + 1] - 1) * 100, 3), '5MA狀態', i.s5)
