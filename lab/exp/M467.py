# M-467：Snsheng 123 訊號後的風險報酬與 5～10 日報酬（描述性；登記見 registry_M.md M-467）
# 訊號照 TradingView「Snsheng 123 進場」（Pine v5）逐行移植，用加權指數日 OHLC；報酬用 TX 連續合約（M-463）。
import sys
from pathlib import Path
import numpy as np, pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'exp'))
import M463 as B

SEGS = {'探索 2007–15': ('2007-01-01', '2015-12-31'), '確認 2016–24/11': ('2016-01-01', '2024-11-24')}


def snsheng123(O, H, L, C):
    """回傳 list of (bar, side, stop_level)。side＝+1 做多（O）／−1 做空（X）；stop_level＝2 的價位。"""
    n = len(C)
    def fH(k, d): return H[k] if d > 0 else -L[k]
    def fL(k, d): return L[k] if d > 0 else -H[k]
    def fO(k, d): return O[k] if d > 0 else -O[k]
    def fC(k, d): return C[k] if d > 0 else -C[k]
    def realL(k, d): return L[k] if d > 0 else H[k]
    dir_ = 0; rh = rl = np.nan; s = 0; lastLow = 0; m = 0; ph = 0; T = -1; pmin = -1; started = False
    bearKey = bullKey = np.nan; bearKeyBar = bullKeyBar = 0; bearArmed = bullArmed = False
    lp = 0; lBottom = lLeg = l2 = np.nan; lLegBar = 0; lPull = False; l2Bar = 0
    sp = 0; sTop = sLeg = s2 = np.nan; sLegBar = 0; sPull = False; s2Bar = 0
    out = []
    for i in range(n):
        # ── 結構 ──
        if i < 5:
            rh = H[i] if np.isnan(rh) else max(rh, H[i]); rl = L[i] if np.isnan(rl) else min(rl, L[i])
        elif not started:
            up, dn = H[i] > rh, L[i] < rl
            if up and dn: dir_ = 1 if C[i] >= O[i] else -1
            elif up: dir_ = 1
            elif dn: dir_ = -1
            if dir_ != 0:
                started = True; s = 0
                for k in range(1, i + 1):           # fH/fL 的 k 是絕對 K 棒位置；嚴格 < → 取最早的最低點
                    if fL(k, dir_) < fL(s, dir_): s = k
                lastLow = s; m = s
                for k in range(s, i + 1):
                    if fH(k, dir_) >= fH(m, dir_): m = k
                ph = 0; T = -1; pmin = -1
        else:
            again = True; guard = 0
            while again and guard < 4:
                again = False; guard += 1
                if ph == 0:
                    if fH(i, dir_) > fH(m, dir_):
                        if fL(i, dir_) < fL(m, dir_) and i > m:
                            if fC(i, dir_) >= fO(i, dir_):
                                lastLow = i; m = i
                            else:
                                T = i; pmin = i; ph = 1; again = True
                        else:
                            m = i
                    elif fH(i, dir_) == fH(m, dir_):
                        m = i
                    elif fL(i, dir_) < fL(m, dir_):
                        T = m; pmin = i; ph = 1; again = True
                elif fH(i, dir_) > fH(T, dir_) and i > T:
                    deep = fL(i, dir_) < fL(pmin, dir_); red = fC(i, dir_) >= fO(i, dir_)
                    if deep and red: pmin = i
                    lastLow = pmin; m = i; ph = 0
                    if deep and not red:
                        T = i; pmin = i; ph = 1; again = True
                else:
                    if fL(i, dir_) < fL(pmin, dir_): pmin = i
                    if fL(i, dir_) < fL(lastLow, dir_):
                        dir_ = -dir_; m = i
                        if i > T:
                            m = T + 1
                            for k in range(T + 1, i + 1):
                                if fH(k, dir_) >= fH(m, dir_): m = k
                        lastLow = T; ph = 0
        if not (started and i > 5):
            continue
        keyLv = realL(lastLow, dir_)
        if dir_ < 0 and (np.isnan(bearKey) or keyLv != bearKey):
            bearKey = keyLv; bearKeyBar = lastLow; bearArmed = True
        if dir_ > 0 and (np.isnan(bullKey) or keyLv != bullKey):
            bullKey = keyLv; bullKeyBar = lastLow; bullArmed = True
        # ── 做多 ──
        if lp == 1:
            if L[i] < lBottom: lp = 0
            elif lPull and C[i] > lLeg: out.append((i, 1, l2)); lp = 0
            elif (not lPull) and H[i] >= lLeg: lLeg = H[i]; lLegBar = i
            elif i > lLegBar:
                lPull = True
                if np.isnan(l2) or L[i] < l2: l2 = L[i]; l2Bar = i
        if bearArmed and not np.isnan(bearKey) and C[i] > bearKey:
            bearArmed = False; lp = 1
            lBottom = L[bearKeyBar:i + 1].min(); lLeg = H[i]; lLegBar = i; lPull = False; l2 = np.nan; sp = 0
        # ── 做空 ──
        if sp == 1:
            if H[i] > sTop: sp = 0
            elif sPull and C[i] < sLeg: out.append((i, -1, s2)); sp = 0
            elif (not sPull) and L[i] <= sLeg: sLeg = L[i]; sLegBar = i
            elif i > sLegBar:
                sPull = True
                if np.isnan(s2) or H[i] > s2: s2 = H[i]; s2Bar = i
        if bullArmed and not np.isnan(bullKey) and C[i] < bullKey:
            bullArmed = False; sp = 1
            sTop = H[bullKeyBar:i + 1].max(); sLeg = L[i]; sLegBar = i; sPull = False; s2 = np.nan; lp = 0
    return out


def held_ohlc(f, exp, cf):
    """每日持有合約（前一日收盤後持有者）的開高低收。"""
    P = {k: f.pivot_table(index='date', columns='contract_date', values=v, aggfunc='first').reindex(cf.index)
         for k, v in (('h', 'max'), ('l', 'min'))}
    P = {k: v.where(v > 0) for k, v in P.items()}
    held = cf.held.to_numpy()
    out = {}
    for k, M in P.items():
        out[k] = np.array([M.at[d, c] if (c is not None and c in M.columns) else np.nan for d, c in zip(cf.index, held)])
    return out['h'], out['l']


def main():
    f, exp, ix, tr = B.load(); cf = B.continuous(f, exp)
    hh, ll = held_ohlc(f, exp, cf)
    o, c, cp = cf.o.to_numpy(), cf.c.to_numpy(), cf.cprev.to_numpy()
    hh = np.where(np.isnan(hh), np.fmax(o, c), hh); ll = np.where(np.isnan(ll), np.fmin(o, c), ll)
    fd = cf.index; pos_of = {d: i for i, d in enumerate(fd)}
    ixa = ix.loc[:fd[-1]]
    sig = snsheng123(ixa.open.to_numpy(), ixa['max'].to_numpy(), ixa['min'].to_numpy(), ixa.close.to_numpy())
    # 價格累乘因子：把每日持有合約的價格接成可比較的序列（換月日以新合約前收對舊合約收盤的比例調整）
    adj = np.ones(len(fd))
    for j in range(1, len(fd)):
        adj[j] = adj[j - 1] * (c[j - 1] / cp[j] if cf.held.iloc[j] != cf.held.iloc[j - 1] and cp[j] > 0 else 1.0)
    # 統一成「第一個合約的價格水準」：價格 × adj
    O_, H_, L_, C_ = o * adj, hh * adj, ll * adj, c * adj
    rows = []
    for (bi, side, lv) in sig:
        d0 = ixa.index[bi]
        if d0 not in pos_of: continue
        t = pos_of[d0]
        if t + 21 >= len(fd): continue
        cl = ixa.close.iloc[bi]; dpct = (cl - lv) / cl * side
        if not (dpct > 0): continue
        E = O_[t + 1]; stop = E * (1 - side * dpct)
        def mfe(h):
            best = 0.0; hit = False
            for j in range(t + 1, t + 1 + h):
                if side > 0:
                    adv = (L_[j] <= stop); fav = (H_[j] - E) / (E * dpct)
                else:
                    adv = (H_[j] >= stop); fav = (E - L_[j]) / (E * dpct)
                if adv:
                    # 當天先碰停損（保守）：只計開盤前的有利幅度
                    fav_open = side * (O_[j] - E) / (E * dpct)
                    best = max(best, fav_open if j > t + 1 else 0.0); hit = True; break
                best = max(best, fav)
            return best, hit
        m10, hit10 = mfe(10); m20, hit20 = mfe(20)
        seg = H_[t + 1:t + 11]; sgl = L_[t + 1:t + 11]
        mfe_free = (seg.max() - E) / E if side > 0 else (E - sgl.min()) / E
        mae_free = (sgl.min() - E) / E if side > 0 else (E - seg.max()) / E
        r5 = side * (O_[t + 6] / E - 1); r10 = side * (O_[t + 11] / E - 1)
        rows.append(dict(date=d0, side=side, d=dpct, m10=m10, m20=m20, hit10=hit10, mfe_free=mfe_free, mae_free=mae_free, r5=r5, r10=r10))
    D = pd.DataFrame(rows).set_index('date')
    # 全部日子同方向持有 h 日（開對開）
    fw = {h: pd.Series(np.r_[O_[1 + h:] / O_[1:-h] - 1, [np.nan] * (h + 1)], index=fd) for h in (5, 10)}

    L_out = ['# M-467：Snsheng 123 訊號後的風險報酬與 5～10 日報酬（TX 日線；t+1 開盤進場；開對開、不扣成本）\n',
             f'訊號總數 {len(sig)}（1999～2024-11-24 全部），其中 2007 起計入兩段：{len(D.loc["2007":])} 筆。\n']
    rng = np.random.default_rng(467); verdict = []; diffs10 = {}; pooled = []
    for seg, (a, b) in SEGS.items():
        X = D.loc[a:b]; yrs = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25
        L_out.append(f'## {seg}（{len(X)} 筆，每年 {len(X) / yrs:.1f} 筆；多 {int((X.side > 0).sum())}、空 {int((X.side < 0).sum())}）\n')
        L_out.append(f'停損距離 d：中位數 {X.d.median():.2%}，25%～75% 分位 {X.d.quantile(.25):.2%}～{X.d.quantile(.75):.2%}，最小 {X.d.min():.2%}、最大 {X.d.max():.2%}\n')
        L_out.append('| 方向 | 筆數 | 10 日停損前最大 R 中位數 | 達 0.5R | 達 1R | 達 1.5R | 達 2R | 達 3R | 10 日內碰停損 | 20 日停損前到 1R／2R |\n|---|---|---|---|---|---|---|---|---|---|')
        for lab, Y in (('多', X[X.side > 0]), ('空', X[X.side < 0]), ('合計', X)):
            if not len(Y): continue
            L_out.append(f'| {lab} | {len(Y)} | {Y.m10.median():.2f} | ' + ' | '.join(f'{(Y.m10 >= k).mean():.0%}' for k in (0.5, 1, 1.5, 2, 3))
                         + f' | {Y.hit10.mean():.0%} | {(Y.m20 >= 1).mean():.0%}／{(Y.m20 >= 2).mean():.0%} |')
        L_out.append('\n| 方向 | 5 日平均／中位數／獲利比例 | 10 日平均／中位數／獲利比例 | 全部日子同方向 5 日／10 日平均（中位數） | 10 日不管停損：最大有利／最大不利中位數 |\n|---|---|---|---|---|')
        for lab, Y, sg in (('多', X[X.side > 0], 1), ('空', X[X.side < 0], -1)):
            if not len(Y): continue
            b5, b10 = sg * fw[5].loc[a:b], sg * fw[10].loc[a:b]
            L_out.append(f'| {lab} | {Y.r5.mean():+.2%}／{Y.r5.median():+.2%}／{(Y.r5 > 0).mean():.0%} | {Y.r10.mean():+.2%}／{Y.r10.median():+.2%}／{(Y.r10 > 0).mean():.0%} | '
                         f'{b5.mean():+.2%}（{b5.median():+.2%}）／{b10.mean():+.2%}（{b10.median():+.2%}） | {Y.mfe_free.median():+.2%}／{Y.mae_free.median():+.2%} |')
        base10 = np.where(X.side > 0, fw[10].loc[a:b].mean(), -fw[10].loc[a:b].mean())
        ex = X.r10.to_numpy() - base10; diffs10[seg] = ex.mean(); pooled.append(pd.Series(ex, index=X.index))
        hit1 = (X.m10 >= 1).mean(); verdict.append(ex.mean() >= 0.005 and hit1 > 0.5)
        L_out.append(f'\n合計：方向調整後 10 日報酬減同方向全部日子平均 = **{ex.mean():+.2%}**；10 日停損前到 1R 比例 **{hit1:.0%}**\n')
    P = pd.concat(pooled).sort_index(); v = P.to_numpy(); nb = max(1, len(v) // 6); bs = []
    # 區塊抽樣：以約 60 個交易日的時間區塊為單位（依日期分塊）
    blk = (P.index.to_period('Q')).astype(str); ub = blk.unique(); grp = {u: v[blk == u] for u in ub}
    for _ in range(1000):
        pick = rng.choice(ub, len(ub)); x = np.concatenate([grp[u] for u in pick]); bs.append(x.mean())
    ci = np.percentile(bs, [5, 95])
    ok = all(verdict) and ci[0] > 0
    L_out.append(f'兩段合併超額 10 日報酬的季區塊抽樣 90% 區間［{ci[0]:+.2%}，{ci[1]:+.2%}］\n')
    L_out.append(f'**提名條件：{"通過" if ok else "不通過"}**（兩段超額 ' + '、'.join(f'{k} {x:+.2%}' for k, x in diffs10.items()) + '）')
    L_out.append('\n逐年訊號數與 10 日方向調整報酬平均：' + '；'.join(
        f'{y} {len(g)}筆 {g.r10.mean():+.1%}' for y, g in D.loc['2007':'2024-11-24'].groupby(D.loc['2007':'2024-11-24'].index.year)))
    head = f'{"提名" if ok else "不提名"}；10 日超額 ' + '/'.join(f'{x:+.2%}' for x in diffs10.values()) + f'；10 日停損前到 1R ' + '/'.join(
        f'{(D.loc[a:b].m10 >= 1).mean():.0%}' for a, b in SEGS.values())
    return dict(summary='\n'.join(L_out), headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
