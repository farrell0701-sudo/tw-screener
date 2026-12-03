# M-281：X（L-165，E1 引擎）與 X1（定版強勢池策略，單獨）在獲利與回撤上的差異來源（描述性；全部代碼 2005–2024）。
# 執行：python lab/core/run.py M-281
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank, evalu as E
import L171, M263, M266
from L165 import SEEDS, NP, END, SEGS, seg


def stats(r, trm):
    a = (1 + r).prod() ** (252 / len(r)) - 1; v = r.std() * np.sqrt(252)
    eq = (1 + r).cumprod(); dd = float((eq / eq.cummax() - 1).min())
    return a, v, a / v if v > 0 else np.nan, dd


def main():
    B = Base(); S = L171.XFix(B); d = B.dates
    trr = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), float), index=d).loc[:END]
    s1 = pd.Series(np.asarray(B.get('BELOW200'), bool), index=d); s2 = pd.Series(np.asarray(B.get('BEAR_BULLLINE'), bool), index=d)
    XP = [S.path(p, ('all', 10, 1.0), 'E1', sb)[0] for sb in SEEDS for p in range(NP)]
    rs = rank.RankSim(engine.load_spec('x1'), B); X1P, X1T, X1E = [], [], []
    for sb in SEEDS:
        o = rs.run(NP, seed_base=sb, end=S.TEND); X1P += [p.loc[:END] for p in o['paths']]
        if sb == SEEDS[0]: X1T = [t for tl in o['trades'] for t in tl]; X1E = o['expo']
    xm, x1m = E.path_mean(XP), E.path_mean(X1P); D = xm.index.intersection(x1m.index); xm, x1m = xm.loc[D], x1m.loc[D]
    x1e = pd.concat([e.loc[:END] for e in X1E], axis=1).mean(axis=1).reindex(D)
    CO = M266.cohorts(S)
    xexpo = pd.Series(np.nan, index=d)
    for (t, c, i0, i1) in CO: xexpo.iloc[i0:i1] = min(len(c) * 0.8, 10) / 10
    xexpo = xexpo.reindex(D)
    TX, T1 = seg(XP, trr), seg(X1P, trr)
    L = ['# M-281：X（L-165，E1 引擎）與 X1（定版強勢池，單獨 100%）的獲利與回撤差異來源（2005–2024）\n']
    L.append('兩者皆 3 組種子 × 100 路徑、含成本、到 2024-12-31。X 曝險為名目值（每月 min(候選 × 0.8, 10) ÷ 10，含 20% 隨機略過的近似）。\n')
    # ---- 1 績效 ----
    L.append('## 一、績效\n'); L.append('| 策略 | ' + ' | '.join(SEGS) + ' |'); L.append('|' + '---|' * (len(SEGS) + 1))
    for nm, T_ in (('X', TX), ('X1', T1)):
        L.append(f'| {nm} | ' + ' | '.join(f"{T_.loc[s,'年化']:+.1%}／{T_.loc[s,'回撤']:.1%}／{T_.loc[s,'Calmar']:.2f}" for s in SEGS) + ' |')
    L.append('\n格式：年化／最大回撤／Calmar（路徑中位數）。\n')
    mX, m1, mT = (1 + xm).resample('ME').prod() - 1, (1 + x1m).resample('ME').prod() - 1, (1 + trr.reindex(D)).resample('ME').prod() - 1
    def beta(m): return float(np.cov(m, mT)[0, 1] / np.var(mT, ddof=1))
    def cap(m, up): k = mT > 0 if up else mT < 0; return float(m[k].mean() / mT[k].mean())
    aX, vX, shX, ddX = stats(xm, trr); a1, v1, sh1, dd1 = stats(x1m, trr)
    L.append('| 項目（2005–2024，路徑平均） | X | X1 |'); L.append('|---|---|---|')
    for nm, a, b in (('年化報酬', f'{aX:+.1%}', f'{a1:+.1%}'), ('年化波動', f'{vX:.1%}', f'{v1:.1%}'), ('Sharpe', f'{shX:.2f}', f'{sh1:.2f}'),
                     ('最大回撤（路徑平均淨值）', f'{ddX:.1%}', f'{dd1:.1%}'), ('平均曝險', f'{xexpo.mean():.0%}', f'{x1e.mean():.0%}'),
                     ('年化 ÷ 平均曝險', f'{aX / xexpo.mean():+.1%}', f'{a1 / x1e.mean():+.1%}'),
                     ('beta（月，對加權報酬指數）', f'{beta(mX):.2f}', f'{beta(m1):.2f}'),
                     ('上漲月捕獲率', f'{cap(mX, True):.2f}', f'{cap(m1, True):.2f}'), ('下跌月捕獲率', f'{cap(mX, False):.2f}', f'{cap(m1, False):.2f}')):
        L.append(f'| {nm} | {a} | {b} |')
    L.append(f'\n- 兩者日報酬相關 {xm.corr(x1m):.2f}；月報酬相關 {mX.corr(m1):.2f}')
    L.append('\n| 大盤狀態（前一日） | 天數占比 | X 年化 | X1 年化 | X1 平均曝險 |'); L.append('|---|---|---|---|---|')
    for nm, st in (('S1 200 日線上', ~s1), ('S1 200 日線下', s1), ('S2 多空點上', ~s2), ('S2 多空點下', s2)):
        k = st.shift(1, fill_value=False).reindex(D).fillna(False)
        an = lambda r: (1 + r[k]).prod() ** (252 / k.sum()) - 1
        L.append(f'| {nm} | {k.mean():.0%} | {an(xm):+.1%} | {an(x1m):+.1%} | {x1e[k].mean():.0%} |')
    # ---- 2 獲利來源 ----
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    YX, Y1 = yr(xm), yr(x1m)
    L.append('\n## 二、獲利來源\n\n### 逐年報酬（路徑平均）\n'); L.append('| 年 | X | X1 | X − X1 |'); L.append('|---|---|---|---|')
    for y in YX.index: L.append(f'| {y} | {YX[y]:+.1%} | {Y1[y]:+.1%} | {(YX[y] - Y1[y]) * 100:+.1f}pt |')
    L.append(f'\n- X 贏 X1 的年份 {(YX > Y1).sum()}／{len(YX)}')
    # 部位層
    T1 = pd.DataFrame(X1T, columns=['code', 'd0', 'd1', 'w', 'ret', 'days', 'why', 'st', 'lk'])
    T1 = T1[(T1.d0 >= pd.Timestamp('2005-01-01')) & (T1.d1 <= END)]
    OA, Cf, V = S.OA, S.Cf, S.V; xr = []
    for (t, c, i0, i1) in CO:
        if d[t].year > 2024 or i1 >= S.TEND: continue
        p0 = OA[i0, c]; ok = V[i1, c] & (OA[i1, c] > 0); p1 = np.where(ok, OA[i1, c], Cf[i1 - 1, c])
        xr += list(p1 / p0 - 1 - 0.0077)
    XR = pd.Series(xr)
    def pos_stats(r, days=None):
        pos = r[r > 0]; top = r[r >= r.quantile(0.9)]; w5 = r[r <= r.quantile(0.05)]
        out = dict(n=len(r), win=(r > 0).mean(), aw=pos.mean(), al=r[r <= 0].mean(), top=top.clip(lower=0).sum() / pos.sum(), w5=w5.mean(), mean=r.mean())
        if days is not None: out['days'] = days.mean()
        return out
    sx, s1_ = pos_stats(XR), pos_stats(T1.ret, T1.days)
    L.append('\n### 每筆部位（X＝每檔每月，扣來回成本 0.77% 的近似；X1＝每筆交易，種子 1000 的 100 條路徑）\n')
    L.append('| 項目 | X | X1 |'); L.append('|---|---|---|')
    L.append(f"| 筆數 | {sx['n']:,} | {s1_['n']:,}（每路徑每年約 {s1_['n'] / 100 / 20:.0f} 筆） |")
    L.append(f"| 平均持有 | 約 21 個交易日 | {s1_['days']:.0f} 個交易日 |")
    for nm, k, f in (('勝率', 'win', '{:.0%}'), ('平均每筆', 'mean', '{:+.1%}'), ('平均賺', 'aw', '{:+.1%}'), ('平均賠', 'al', '{:+.1%}'),
                     ('最高 10% 占總獲利', 'top', '{:.0%}'), ('最差 5% 平均', 'w5', '{:+.1%}')):
        L.append(f'| {nm} | {f.format(sx[k])} | {f.format(s1_[k])} |')
    L.append('\n### X1 出場原因\n'); L.append('| 原因 | 占比 | 平均報酬 | 平均持有天數 |'); L.append('|---|---|---|---|')
    for w, g in T1.groupby('why'): L.append(f'| {w} | {len(g) / len(T1):.0%} | {g.ret.mean():+.1%} | {g.days.mean():.0f} |')
    # ---- 3 回撤來源 ----
    L.append('\n## 三、回撤來源（路徑平均淨值，≥ 10% 的回撤段）\n')
    EX, E1_ = M263.episodes(xm), M263.episodes(x1m)
    def span(e): return pd.date_range(e['peak'], e['trough'], freq='B')
    def overlap(A, Bs):
        a = set().union(*[set(xm.loc[e['peak']:e['trough']].index) for e in A]) if A else set()
        b = set().union(*[set(xm.loc[e['peak']:e['trough']].index) for e in Bs]) if Bs else set()
        return len(a & b) / max(len(a), 1)
    L.append(f'- X {len(EX)} 段、X1 {len(E1_)} 段；X 回撤段的天數中落在 X1 回撤段內的比例 {overlap(EX, E1_):.0%}；反過來 {overlap(E1_, EX):.0%}\n')
    J2 = 0
    for nm, Eps, mine, other, oth in (('X', EX, xm, x1m, 'X1'), ('X1', E1_, x1m, xm, 'X')):
        L.append(f'### {nm} 最大 5 段\n'); L.append(f'| 前高 → 谷底 | 天數 | {nm} | 同期 {oth} | 同期大盤 TR | S1 200 日線下占比 | S2 多空點下占比 | X1 平均曝險 |'); L.append('|---|---|---|---|---|---|---|---|')
        for e in sorted(Eps, key=lambda e: e['depth'])[:5]:
            w = slice(e['peak'], e['trough']); seg_ = mine.loc[w].iloc[1:]
            ot = (1 + other.loc[w].iloc[1:]).prod() - 1; mk = (1 + trr.loc[w].iloc[1:]).prod() - 1
            b1, b2, ex1 = s1.loc[w].mean(), s2.loc[w].mean(), x1e.loc[w].mean()
            if nm == 'X' and b1 >= 0.5 and ex1 < 0.5: J2 += 1
            L.append(f"| {e['peak']:%Y-%m-%d} → {e['trough']:%Y-%m-%d} | {len(seg_)} | {e['depth']:.1%} | {ot:+.1%} | {mk:+.1%} | {b1:.0%} | {b2:.0%} | {ex1:.0%} |")
        L.append('')
    # ---- 4 持股重疊 ----
    rd = np.array(S.rd); xmask = {}
    for (t, c, i0, i1) in CO: m = np.zeros(B.N, bool); m[c] = True; xmask[t] = m
    key = {k: i for i, k in enumerate(B.keys)}; tot = inx = 0
    for r in T1.itertuples():
        j = key.get(r.code)
        if j is None: continue
        i_0, i_1 = d.get_loc(r.d0), d.get_loc(r.d1)
        for i in range(i_0, i_1):
            k = rd[rd <= i - 1]
            if len(k) == 0 or k[-1] not in xmask: continue
            tot += 1; inx += xmask[k[-1]][j]
    L.append('## 四、持股重疊\n')
    L.append(f'- X1 持股日中，該股同時是當月 X 候選的比例：{inx / max(tot, 1):.0%}（{tot:,} 個持股日）')
    L.append('- X 候選中在 T_ld 池的比例：約 39%（M-280 乙）')
    # 判讀
    gr = aX - a1; ga = aX / xexpo.mean() - a1 / x1e.mean()
    J1 = '成立' if abs(ga) <= 0.5 * abs(gr) else '不成立'
    J3 = '成立' if s1_['w5'] > sx['w5'] + 0.05 else '不成立'
    L.append(f'\n## 判讀\n\n- ① 報酬差主要來自曝險：年化差 {gr * 100:+.1f}pt，曝險調整後 {ga * 100:+.1f}pt → **{J1}**')
    L.append(f'- ② 回撤差主要來自擇時：X 最大 5 段中，X1 同期在 200 日線下 ≥ 50% 且曝險 < 50% 的段數 {J2}／5 → **{"成立" if J2 >= 3 else "不成立"}**')
    L.append(f"- ③ 停損有助於回撤：最差 5% 部位平均 X1 {s1_['w5']:+.1%} vs X {sx['w5']:+.1%} → **{J3}**")
    head = f"①報酬差來自曝險 {J1}；②回撤差來自擇時 {'成立' if J2 >= 3 else '不成立'}（{J2}／5）；③停損有助 {J3}；X 年化 {aX:+.1%}／回撤 {ddX:.1%}、X1 {a1:+.1%}／{dd1:.1%}"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={'X E1': xm, 'X1 單獨': x1m}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
