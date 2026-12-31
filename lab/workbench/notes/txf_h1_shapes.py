"""小時 K 基本結構總表的定義（2026-12-31 使用者同意；「09 跳空回補」樣本太少、不列入；執行見 txf_h1_shapes_run.py，O-214）
寫法都以「偏多」為例，偏空＝價格上下顛倒，同一套規則。最後一根收完才算成立。
大小門檻：和「同一個小時」最近 60 個交易日比（日盤、夜盤各比各的，修正 O-213 夜盤小 K 拉低門檻的問題）。一天＝19 根（日盤資料＝5 根）。
"""
import numpy as np, pandas as pd, sys
from txf_h1_engulf import load, prep, mirror, EX, TW
def slot(v, b, q, k=60):   # 同一個小時、前 k 次（不含自己）的 q 百分位
    o = np.full(len(v), np.nan)
    for s in np.unique(b): i = np.nonzero(b == s)[0]; o[i] = pd.Series(v[i]).rolling(k, min_periods=k).quantile(q).shift(1).to_numpy()
    return o
def shapes(D, V, day, dn0=14):
    O, H, L, C, b = D['O'], D['H'], D['L'], D['C'], D['b']; n = len(C); S = lambda v, k=1: np.r_[np.full(k, np.nan), v[:-k]]; hi = lambda k: pd.Series(H).rolling(k).max().shift(1).to_numpy(); lo = lambda k: pd.Series(L).rolling(k).min().shift(1).to_numpy()
    bd, rg = np.abs(C - O), H - L; red, blk = C > O, C < O; q75, q50 = slot(bd, b, .75), slot(rg, b, .5); big = bd >= q75; sm = bd <= slot(bd, b, .25); first = np.r_[False, (b[1:] == 0) | (b[1:] == dn0)]; gap = np.abs(O - S(C)); gb = first & (gap >= slot(np.where(first, gap, 0.), b, .75)); up5 = S(C, 1) - S(C, 6); q5 = slot(-up5, b, .95, 60); r1 = hi(day) - lo(day); nar = r1 <= pd.Series(r1).rolling(60 * day).quantile(.25).shift(1).to_numpy(); vq = slot(V, b, .9)
    B = lambda v, k=1: np.r_[np.zeros(k, bool), v[:-k]]; w5 = 5 * day; nh = C > hi(w5); rec = pd.Series(nh).rolling(day).max().shift(1).fillna(0).to_numpy() > 0; pull = hi(day) - pd.Series(L).rolling(3).min().to_numpy() >= 2 * D['A']
    bh = lambda k: pd.Series(H).rolling(day).max().shift(k * day).to_numpy(); bl = lambda k: pd.Series(L).rolling(day).min().shift(k * day).to_numpy()
    R = {}
    R['01 長紅收高'] = red & big & (H - C <= .25 * rg)
    R['02 長下影'] = (np.minimum(O, C) - L >= .6 * rg) & (rg >= q50)
    R['03 爆量長紅'] = red & big & (V >= vq)
    R['04 吞噬'] = B(blk & big) & red & (C > S(H))
    R['05 外包收強'] = (L < S(L)) & (C > S(H)) & red
    R['06 內包後突破'] = B((H <= S(H)) & (L >= S(L))) & (C > S(H, 2))
    R['07 掃前日低收回'] = (L < lo(day)) & (C > lo(day)) & (rg >= q50)
    R['08 跳空續走'] = gb & (O > S(C)) & red
    R['09 跳空回補'] = gb & (O < S(C)) & (C >= S(C))
    R['10 連三紅'] = red & B(red) & B(red, 2) & (C > S(C)) & (S(C) > S(C, 2))
    R['11 連三黑後轉強'] = B(blk) & B(blk, 2) & B(blk, 3) & red & (C > S(H))
    R['12 晨星'] = B(blk & big, 2) & B(sm) & red & (C > (S(O, 2) + S(C, 2)) / 2)
    R['13 急跌後首根紅K'] = (up5 <= -q5) & B(blk) & red
    R['14 盤整突破'] = nar & (C > hi(day))
    R['15 創五日新高'] = nh & ~B(rec | nh)
    R['16 突破拉回轉強'] = rec & pull & red & (C > S(H))
    R['17 高低點墊高'] = (bh(0) > bh(1)) & (bh(1) > bh(2)) & (bl(0) > bl(1)) & (bl(1) > bl(2))
    ok = D['ok'].copy(); ok[:60 * day + 3 * day] = False; out = {}
    for k, v in R.items():
        i = np.nonzero(np.asarray(v, bool) & ok)[0]; keep = []; last = -99
        for t in i:
            if t - last > 5: keep.append(t); last = t
        out[k] = np.array(keep, int)
    return out
def data(which, m=60):
    D = load(2017, 2020, '2017-05-15', '2020-12-31', ['day', 'night'], m) if which == 'all' else load(2011, 2016, '2011-01-01', '2016-12-31', ['day'], m); ys = range(2017, 2021) if which == 'all' else range(2011, 2017); x = pd.concat([pd.read_parquet(TW / f'{y}.parquet', columns=['ts', 'contract_date', 'volume_x2', 'trade_date']) for y in ys]); x['e'] = x.contract_date.map(EX); x = x[x.e > x.trade_date]; v = x.sort_values(['ts', 'e']).drop_duplicates('ts').set_index('ts').volume_x2.reindex(pd.DatetimeIndex(D['ts'])).fillna(0).to_numpy(float); D['V'] = np.add.reduceat(v, D['bs']); return D
if __name__ == '__main__':
    tab = {}
    for w, day, nm in (('all', 19, '全日盤17-20'), ('day', 5, '日盤11-16')):
        D0 = data(w)
        for side in ('多', '空'): D = prep(dict(D0) if side == '多' else mirror(D0)); tab[f'{nm} {side}'] = {k: len(v) for k, v in shapes(D, D0['V'], day).items()}
        C = D0['C']; r5 = (C[5:] / C[:-5] - 1) * 100; sdv = sdv if w == 'day' else r5.std(); print(nm, '小時K', len(C), '根；任一根之後 5 根報酬標準差 %.3f%%、19 根 %.3f%%' % (r5.std(), ((C[19:] / C[:-19] - 1) * 100).std()), '；平均振幅日盤／夜盤（點）', [round(float(((D0['H'] - D0['L']) / D0['f'][D0['bs']])[g].mean()), 1) for g in (D0['b'] >= 14, D0['b'] < 14) if g.any()])
    T = pd.DataFrame(tab); T['17-20合計'] = T.iloc[:, 0] + T.iloc[:, 1]; T['11-16合計'] = T.iloc[:, 2] + T.iloc[:, 3]; T['可分辨差距%'] = 3 * sdv / np.sqrt(T['17-20合計'].clip(lower=1)); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 200); print(T.round(3).to_string())
