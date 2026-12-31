"""O-215：O-214 唯一過關格「盤整突破＋順勢（日線 5MA）」的檢查（寫於看任何檢查結果之前；O-214 的這格數字已看過）
提醒：O-214 兩張表合計 48 格，這格 z 2.915 只比 32 格運氣線 2.81 高一點；A、B 合看可能不過。O-212 曾觀察到「近 5 日安靜時開盤突破較好」（2012～2016 日盤），同一現象的第二個角度，但資料與重現段重疊。
規則：前 19 根（日盤 5 根）高低區間 ≤ 自己過去 60 天同長度區間的 25 百分位；收盤突破區間高點；前一日收盤 > 5 日均線 → 下一分鐘開盤做多，第 5 根收盤出。空單顛倒。
檢查（事前列完）：①獨立重算 ②拆條件：突破但不窄／窄但沒突破／窄突破逆勢，同樣量尺 ③鄰近參數一次改一個：窄 15／35 百分位；區間 0.5／2 天；均線 3／10／20 日；持有 3／8／19 根（共 10 個）④可交易：成本 3.6 點＋期交稅十萬分之四、一次一口、使用者三條標準、去掉最好 5 筆、分年 ⑤多空、日夜盤分開 ⑥48 格合併的運氣線。
往下設計進出場的條件：① 相符；② 目標格高於三個拆解格；③ 10 個鄰居兩段資料至少 7 個都為正、且主段至少一半 ≥0.05%；④ 兩段資料每筆淨報酬皆正。任一不成立 → 維持線索，不設計。
事前預期：①相符 97%；③過 40%；④兩段皆正 60%；淨夏普 0.3～0.9；四項全過 25%。"""
import numpy as np, pandas as pd
from txf_h1_shapes import data, slot; from txf_h1_engulf import prep, mirror, LAB; from txf_h1_shapes_run import zz
def ev(D0, day, nq=.25, ln=1., ma=5, h=5, kind='main', pool=None):   # pool：給空清單就收下每個事件的對照報酬（畫圖用）
    out = []; dy = D0['days']; wkd = pd.Series(dy).dt.to_period('W').astype(str).to_numpy(); k = max(2, int(round(ln * day)))
    for side in ('多', '空'):
        D = prep(dict(D0) if side == '多' else mirror(D0)); C, H, L, O, b, bd = (D[q] for q in ('C', 'H', 'L', 'O', 'b', 'bd')); n = len(C); p0 = np.r_[D['M'][0][D['be'][:-1] + 1], np.nan]; R = np.r_[(C[h:] - p0[:-h]) / np.abs(p0[:-h]) * 100, np.full(h, np.nan)]; hi, lo = pd.Series(H).rolling(k).max().shift(1).to_numpy(), pd.Series(L).rolling(k).min().shift(1).to_numpy(); r1 = hi - lo; nar = r1 <= pd.Series(r1).rolling(60 * day).quantile(nq).shift(1).to_numpy(); brk = C > hi
        last = pd.Series(C).groupby(bd).last(); m = last.rolling(ma).mean(); z = (last > m).astype(float); z[m.isna()] = np.nan; st = z.shift(1).reindex(bd).to_numpy(); up, dn_ = st == 1, st == 0; sz = (H - L) / slot(H - L, b, .5); col = C > O; dn = b >= 14; ok = D['ok'] & np.isfinite(sz) & np.isfinite(R) & np.isfinite(st); ok[:63 * day] = False
        S = {'main': nar & brk & up, 'wide': ~nar & brk & up, 'nobrk': nar & ~brk & up & col, 'against': nar & brk & dn_}[kind]; i = np.nonzero(S & ok)[0]; T = []; lt = -99
        for t in i:
            if t - lt > 5: T.append(t); lt = t
        isin = np.zeros(n, bool); isin[T] = True
        for t in T:
            c = ok & ~isin & (col == col[t]) & (dn == dn[t]) & (st == st[t]) & (np.abs(bd - bd[t]) <= 120) & (np.abs(sz / sz[t] - 1) <= .25) & (np.abs(np.arange(n) - t) > 5)
            if c.sum() >= 10 and pool is not None: pool.append((side, R[c] - (3.6 / (np.abs(p0[c]) / D['f'][D['be'][c] + 1]) + 4e-5) * 100))
            if c.sum() >= 10: out.append((side, t, R[t], R[t] - R[c].mean(), wkd[bd[t]], dy[bd[t]].year, '日' if b[t] >= 13 else '夜', D['be'][t] + 1, D['be'][t + h], bd[t + h], abs(p0[t]) / D['f'][D['be'][t] + 1]))
    return pd.DataFrame(out, columns='side t r d wk yr ses i0 x xd raw'.split())
def ln_(E): m, se, z = zz(E.d.to_numpy(), E.wk.to_numpy()); return f'{len(E):4d} 次 原始 {E.r.mean():+.3f} 差 {m:+.3f}（{m - 1.96 * se:+.3f}～{m + 1.96 * se:+.3f}）z {z:.2f} 勝率 {(E.r > 0).mean() * 100:.0f}%'
if __name__ == '__main__':
    DD = {'17-20': (data('all'), 19, 2019), '11-16': (data('day'), 5, 2014)}; X = pd.read_pickle(LAB / 'cache/x1sp_daily.pkl')['組合']; M = {k: ev(v[0], v[1]) for k, v in DD.items()}
    print('② 拆條件'); [print(f'  {nm:10s} 17-20 {ln_(ev(*DD["17-20"][:2], kind=k))}｜11-16 {ln_(ev(*DD["11-16"][:2], kind=k))}') for k, nm in (('main', '窄＋突破＋順勢'), ('wide', '不窄＋突破＋順勢'), ('nobrk', '窄＋沒突破＋順勢'), ('against', '窄＋突破＋逆勢'))]
    print('③ 鄰近參數'); N = []
    for nm, kw in (('窄15%', dict(nq=.15)), ('窄35%', dict(nq=.35)), ('區間0.5天', dict(ln=.5)), ('區間2天', dict(ln=2.)), ('3MA', dict(ma=3)), ('10MA', dict(ma=10)), ('20MA', dict(ma=20)), ('抱3根', dict(h=3)), ('抱8根', dict(h=8)), ('抱19根', dict(h=19))): a, b = (ev(*DD[k][:2], **kw) for k in DD); N.append((a.d.mean(), b.d.mean())); print(f'  {nm:8s} 17-20 {ln_(a)}｜11-16 {ln_(b)}')
    N = np.array(N); print('  兩段都正', int((N > 0).all(1).sum()), '／10；主段 ≥0.05', int((N[:, 0] >= .05).sum()), '／10')
    print('④⑤ 可交易與拆分')
    for k, (D0, day, cut) in DD.items():
        E = M[k].copy(); E['net'] = E.r - (3.6 / E.raw + 4e-5) * 100; E = E.sort_values('i0'); keep = []; bz = -1
        for i, x in zip(E.i0, E.x): keep.append(i > bz); bz = x if i > bz else bz
        Q = E[np.array(keep)]; nd = len(D0['days']); dly = np.bincount(Q.xd, Q.net / 100, nd)[63:]; dy = D0['days'][63:]; bx = X.reindex(dy).fillna(0).to_numpy(); wk = pd.Series(dy).dt.to_period('W').astype(str).to_numpy(); w1, bw = pd.Series(dly).groupby(wk).sum(), pd.Series(bx).groupby(wk).sum(); eq = np.cumprod(1 + dly); srt = np.sort(Q.net)[::-1]
        print(f' {k}：{len(Q)} 筆（一年 {len(Q) / len(dy) * 246:.0f}）、每筆淨 {Q.net.mean():+.3f}%、淨勝率 {(Q.net > 0).mean() * 100:.0f}%、賺賠比 {Q.net[Q.net > 0].mean() / -Q.net[Q.net <= 0].mean():.2f}、年化 {(eq[-1] ** (246 / len(dy)) - 1) * 100:+.1f}%、淨夏普 {dly.mean() / dly.std() * 246 ** .5:.2f}、回撤 {(eq / np.maximum.accumulate(eq) - 1).min() * 100:.1f}%、相關 {np.corrcoef(dly, bx)[0, 1]:+.2f}、X1＋SP最差10%週 {w1[bw <= bw.quantile(.1)].mean() * 100:+.2f}%、去最好5筆每筆 {srt[5:].mean():+.3f}；分年合計淨% {({int(a): round(float(b), 1) for a, b in Q.groupby("yr").net.sum().items()})}'); print('   拆分（差%／次）', {f'{a}{b}': (round(float(g.d.mean()), 3), len(g)) for (a, b), g in E.groupby(['side', 'ses'])}, {a: (round(float(g.d.mean()), 3), round(float(g.net.mean()), 3), len(g)) for a, g in E.groupby('side')})
    # ① 獨立重算（pandas 迴圈、不共用函式；主段）
    D = DD['17-20'][0]; f = D['f'][D['bs']]; H, L, C = D['H'], D['L'], D['C']; dayc = {}; 
    for t in range(len(C)): dayc[D['bd'][t]] = C[t]
    rr = [np.nan] * 19 + [H[t - 19:t].max() - L[t - 19:t].min() for t in range(19, len(C))]; res = []; lt = {1: -99, -1: -99}
    for t in range(63 * 19, len(C) - 40):
        q = np.sort(rr[t - 1140:t]); q25 = np.percentile(q, 25); d = D['bd'][t]; pc = [dayc[d - j] for j in range(1, 6)]
        for s in (1, -1):
            if rr[t] <= q25 and (C[t] > H[t - 19:t].max() if s > 0 else C[t] < L[t - 19:t].min()) and s * (pc[0] - np.mean(pc)) > 0 and t - lt[s] > 5: lt[s] = t; o = D['M'][0][D['be'][t] + 1]; res.append(s * (C[t + 5] / o - 1) * 100)
    print('① 獨立重算 17-20：', len(res), '次、原始', round(float(np.mean(res)), 4), '；主程式', len(M['17-20']), round(float(M['17-20'].r.mean()), 4))
