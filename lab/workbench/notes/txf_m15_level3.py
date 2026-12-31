"""O-219：3 天高低點這條線有沒有資訊？（使用者 2026-12-31：「先來做觀察實驗，看 3 天高低點是否真有資訊」）描述性，不是策略；不打開 2021 年以後
【執行前覆盤，寫於看任何結果之前】
查舊：O-218（突破 3 天淨夏普 0.91／−0.06，已看過）、O-206（水平支撐壓力與假線無差別）、O-216（創五日新高 +0.06～0.08%，2011～2016 不重現）、O-200（1～3 日無延續、5 日略反轉）。
資料：主＝全日盤 2017-05～2020（一天 76 根 15 分 K）；重現＝日盤 2011～2016（一天 20 根）。
事件：15 分 K 收盤第一次越過前 3 天（不含本根）高點／低點；同方向一天內只算一次。空方上下顛倒後合併，也分開列。
量尺：下一分鐘開盤 → 1 天後、3 天後收盤（兩個主要長度），另列 1 小時、5 小時；單位＝前 5 天平均日振幅（ADR），避免 2020 年主宰；另附 %。
對照：
  甲 同時段：同一個 15 分鐘時段、前後 120 日、同方向（扣大盤漂移）。
  乙 同動能沒突破：過去 1 天、3 天漲幅（ADR）各差 ±0.35 內、同為日盤／夜盤、收盤還沒越過 3 天高點 → 剩下的才是「線」的資訊。
  丙 假線：3 天高點上下平移 ±0.25、0.5、0.75、1 ADR，第一次越過時同樣計算。
其他描述：①3 天區間位置曲線（跌破低點、十等分、突破高點）②N＝0.5～20 天的形狀（不據以換 N）③突破後分布：大漲、大跌比例與波動 ④突破後 20 根內收回線內的比例 vs 假線。
標準「線有資訊」：1 天或 3 天至少一個，同時 ①主段減乙的 97.5% 單尾 >0（週群聚）②2011～2016 減乙也 >0 ③真線高於 8 條假線平均、週抽樣 ≥95% ④多空兩邊減乙都 >0。
「動能有資訊」：減甲同樣四條中的 ①②④。
事前預期：線有資訊 8%；動能有資訊 20%；假線曲線平滑、真線不特別 80%；突破後波動較大（大漲大跌都多）65%。"""
import numpy as np, pandas as pd, sys
from txf_h1_shapes import data; from txf_h1_engulf import mirror, LAB
rng = np.random.default_rng(219)
def prep(w):
    D0 = data(w, 15); day = 76 if w == 'all' else 20; o = {}
    for sd in ('多', '空'):
        D = dict(D0) if sd == '多' else mirror(D0); H, L = pd.Series(D['H']), pd.Series(D['L']); bd = D['bd']; C = D['C']; n = len(C); adr = (H.groupby(bd).max() - L.groupby(bd).min()).rolling(5).mean().shift(1).reindex(bd).to_numpy(); p0 = np.r_[D['M'][0][D['be'][:-1] + 1], np.nan]; f = lambda h: np.r_[C[h:] - p0[:-h], np.full(h, np.nan)]; HZ = {'1小時': 4, '5小時': 20, '1天': day, '3天': 3 * day} if w == 'all' else {'1小時': 4, '1天': day, '3天': 3 * day}
        R = {k: f(h) / adr for k, h in HZ.items()}; P = {k: f(h) / np.abs(p0) * 100 for k, h in HZ.items()}; m1, m3 = (np.r_[np.full(k, np.nan), C[k:] - C[:-k]] / adr for k in (day, 3 * day)); ok = np.isfinite(adr) & np.isfinite(R['3天']) & np.isfinite(m3); ok[:25 * day] = False
        o[sd] = dict(C=C, H=H, L=L, adr=adr, R=R, P=P, m1=m1, m3=m3, ok=ok, bd=bd, b=D['b'], dn=D['b'] >= 56, day=day, wk=pd.Series(D['days']).dt.to_period('W').astype(str).to_numpy()[bd], yr=D['days'].year.to_numpy()[bd])
    return o
def ev(S, N, dl=0.):   # 第一次收盤越過（高點＋dl×ADR），一天內只算一次
    k = max(2, int(round(N * S['day']))); hi = S['H'].rolling(k).max().shift(1).to_numpy() + dl * S['adr']; c = S['C']; x = (c > hi) & (np.r_[False, c[:-1] <= hi[:-1]]) & S['ok']; T = []; l = -10**9
    for t in np.nonzero(x)[0]:
        if t - l >= S['day']: T.append(t); l = t
    return np.array(T, int), hi
def ctl(S, T, hi, kind):
    out = []; ok = S['ok'].copy(); n = len(ok); br = S['C'] > hi; near = pd.Series(br.astype(float)).rolling(S['day'], min_periods=1).max().to_numpy() > 0
    for t in T:
        if kind == '甲': c = ok & (S['b'] == S['b'][t]) & (np.abs(S['bd'] - S['bd'][t]) <= 120) & (np.arange(n) != t)
        else: c = ok & ~near & (S['dn'] == S['dn'][t]) & (np.abs(S['m1'] - S['m1'][t]) <= .35) & (np.abs(S['m3'] - S['m3'][t]) <= .35)
        out.append(np.nonzero(c)[0])
    return out
def cse(v, w): v = np.asarray(v, float); m = v.mean(); g = pd.Series(v - m).groupby(np.asarray(w)).sum(); return m, np.sqrt((g ** 2).sum()) / len(v)
if __name__ == '__main__':
    pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 220); FIG = {}; VER = {}
    for w, lab in (('all', '主 2017-05～2020'), ('day', '重現 2011～2016')):
        S = prep(w); rows = []; E = []
        for sd in ('多', '空'):
            s = S[sd]; T, hi = ev(s, 3); A, B = ctl(s, T, hi, '甲'), ctl(s, T, hi, '乙')
            for t, a, b in zip(T, A, B):
                r = dict(sd=sd, t=t, wk=s['wk'][t], yr=s['yr'][t], nb=len(b), nb_wk=len(np.unique(s['wk'][b])))
                for k in s['R']: r[k] = s['R'][k][t]; r[k + '%'] = s['P'][k][t]; r[k + '甲'] = r[k] - s['R'][k][a].mean(); r[k + '乙'] = r[k] - s['R'][k][b].mean() if len(b) >= 20 else np.nan
                E.append(r)
        E = pd.DataFrame(E); print(f'\n######## {lab}：突破 {len(E)} 次（多 {(E.sd == "多").sum()}、空 {(E.sd == "空").sum()}）；乙對照中位 {int(E.nb.median())} 根、來自 {int(E.nb_wk.median())} 週；配不到 {(E.nb < 20).sum()}；ADR 中位 {np.nanmedian(S["多"]["adr"] / S["多"]["C"]) * 100:.2f}%')
        for k in S['多']['R']:
            for g_, q in (('合計', E), ('多', E[E.sd == '多']), ('空', E[E.sd == '空'])):
                r = dict(之後=k, 方向=g_, 次=len(q), 原始ADR=q[k].mean(), 原始百分比=q[k + '%'].mean())
                for c in '甲乙': v = q.dropna(subset=[k + c]); m, se = cse(v[k + c], v.wk); r[f'減{c}'] = m; r[f'{c}低'] = m - 1.96 * se; r[f'{c}高'] = m + 1.96 * se; r[f'{c}z'] = m / se
                rows.append(r)
        TB = pd.DataFrame(rows); print(TB.round(3).to_string(index=False)); VER[w] = TB.set_index(['之後', '方向'])
        # 丙 假線
        DL = (-1, -.75, -.5, -.25, 0, .25, .5, .75, 1); FL = {}; r = []
        for dl in DL:
            z = []; 
            for sd in ('多', '空'):
                s = S[sd]; T, hi = ev(s, 3, dl); back = np.array([(s['C'][t + 1:t + 21] < hi[t]).any() for t in T]); z += [(s['wk'][t], s['R']['1天'][t], s['R']['3天'][t], b) for t, b in zip(T, back)]
            z = pd.DataFrame(z, columns=['wk', '1天', '3天', '收回']); FL[dl] = z; m1, s1 = cse(z['1天'], z.wk); m3, s3 = cse(z['3天'], z.wk); r.append(dict(平移ADR=dl, 次=len(z), 一天=m1, 一天誤差=1.96 * s1, 三天=m3, 三天誤差=1.96 * s3, 收回線內=z['收回'].mean() * 100))
        print('丙 假線（3 天高低點往外＋／往內− 平移；合計多空、原始 ADR）'); fl = pd.DataFrame(r); print(fl.round(3).to_string(index=False)); wks = np.unique(S['多']['wk']); wi = {k: i for i, k in enumerate(wks)}; res = {}
        for k in ('1天', '3天'):
            su, ct = (np.zeros((9, len(wks))) for _ in range(2))
            for i, dl in enumerate(DL): j = FL[dl].wk.map(wi).to_numpy(); np.add.at(su[i], j, FL[dl][k]); np.add.at(ct[i], j, 1)
            K = rng.integers(0, len(wks), (4000, len(wks))); mm = su[:, K].sum(2) / ct[:, K].sum(2); d = mm[4] - np.delete(mm, 4, 0).mean(0); res[k] = (d > 0).mean(); print(f'  {k}：真線 − 8 條假線平均 {fl.iloc[4]["一天" if k == "1天" else "三天"] - np.delete(fl["一天" if k == "1天" else "三天"].to_numpy(), 4).mean():+.3f} ADR（95% {np.quantile(d, .025):+.3f}～{np.quantile(d, .975):+.3f}）；真線較高的機率 {res[k] * 100:.0f}%')
        VER[w + 'f'] = res; FIG[w] = [fl]
        # ① 位置曲線（所有 K 棒，只用多方座標）
        s = S['多']; k3 = 3 * s['day']; hi, lo = s['H'].rolling(k3).max().shift(1).to_numpy(), s['L'].rolling(k3).min().shift(1).to_numpy(); pos = (s['C'] - lo) / (hi - lo); g = np.where(s['C'] < lo, 0, np.where(s['C'] > hi, 11, np.clip((pos * 10).astype(int), 0, 9) + 1)); r = []
        for i in range(12):
            m = s['ok'] & (g == i); a, sa = cse(s['R']['1天'][m] - s['R']['1天'][s['ok']].mean(), s['wk'][m]); c, sc = cse(s['R']['3天'][m] - s['R']['3天'][s['ok']].mean(), s['wk'][m]); r.append(dict(位置={0: '跌破低點', 11: '突破高點'}.get(i, f'{(i - 1) * 10}～{i * 10}%'), 根數=int(m.sum()), 一天=a, 一天誤差=1.96 * sa, 三天=c, 三天誤差=1.96 * sc, 一天波動=s['R']['1天'][m].std()))
        pc = pd.DataFrame(r); print('① 3 天區間位置 → 之後報酬（減全體平均，ADR；正＝漲）'); print(pc.round(3).to_string(index=False)); FIG[w].append(pc)
        # ② N 的形狀（減甲）
        r = []
        for N in (.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20):
            z = []
            for sd in ('多', '空'):
                s = S[sd]; T, hi = ev(s, N); A = ctl(s, T, hi, '甲'); z += [(s['wk'][t], s['R']['1天'][t] - s['R']['1天'][a].mean(), s['R']['3天'][t] - s['R']['3天'][a].mean()) for t, a in zip(T, A)]
            z = pd.DataFrame(z, columns=['wk', 'a', 'b']); m1, s1 = cse(z.a, z.wk); m3, s3 = cse(z.b, z.wk); r.append(dict(N天=N, 次=len(z), 一天=m1, 一天誤差=1.96 * s1, 三天=m3, 三天誤差=1.96 * s3))
        nf = pd.DataFrame(r); print('② 突破前 N 天高低點（減同時段對照，ADR）'); print(nf.round(3).to_string(index=False)); FIG[w].append(nf)
        # ③ 分布
        r = []; H3 = []
        for sd in ('多', '空'):
            s = S[sd]; T, hi = ev(s, 3); A, B = ctl(s, T, hi, '甲'), ctl(s, T, hi, '乙'); H3.append((s['R']['3天'][T], [s['R']['3天'][a] for a in A], [s['R']['3天'][b] for b in B if len(b) >= 20]))
        v = np.concatenate([h[0] for h in H3]); q = lambda f, j: np.mean([f(x) for h in H3 for x in h[j]]); fs = {'>+2 ADR%': lambda x: (x > 2).mean() * 100, '<−2 ADR%': lambda x: (x < -2).mean() * 100, '勝率%': lambda x: (x > 0).mean() * 100, '平均絕對幅度': lambda x: np.abs(x).mean()}; print('③ 突破後 3 天分布：', {k: (round(float(f(v)), 2), '甲', round(float(q(f, 1)), 2), '乙', round(float(q(f, 2)), 2)) for k, f in fs.items()}, '；偏態', round(float(pd.Series(v).skew()), 2), '；最好 5 次占合計', round(float(np.sort(v)[-5:].sum()), 1), '／', round(float(v.sum()), 1)); FIG[w].append((v, H3))
        print('分年 減甲 3天', {int(k): (round(float(x['3天甲'].mean()), 2), len(x)) for k, x in E.groupby('yr')})
    print('\n==== 判定'); a, b = VER['all'], VER['day']
    for nm, c in (('線有資訊（減乙）', '乙'), ('動能有資訊（減甲）', '甲')):
        for k in ('1天', '3天'): o = [a.loc[(k, '合計'), f'{c}z'] > 1.96, b.loc[(k, '合計'), f'減{c}'] > 0] + ([VER['allf'][k] >= .95] if c == '乙' else []) + [a.loc[(k, '多'), f'減{c}'] > 0 and a.loc[(k, '空'), f'減{c}'] > 0]; print(nm, k, ''.join('✓' if x else '✗' for x in o))
    pd.to_pickle(FIG, LAB / 'cache/m15_level3.pkl')
