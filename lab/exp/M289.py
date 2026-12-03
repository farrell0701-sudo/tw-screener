# M-289：營收創高池內 W%R50 的可替代因子與聯合因子（全樣本 2005–2024 描述）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M272 import Ctx
from scipy.stats import spearmanr

LT, RT = -0.15, 0.20
NAMES = ['W%R50（負號）', '距250日高', '距20日高', '收盤/MA60', '20日報酬', '60日報酬', '120日報酬', '均線多頭排列', 'T_ld 分數',
         '20日波動', '60日beta', '量能 5/60', '流動性 log成交金額20', 'R1 單月年增', 'log 股價']


def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 15 or np.nanstd(a[m]) == 0: return np.nan
    return spearmanr(a[m], b[m])[0]


def main():
    C = Ctx(); S, B = C.S, C.B; d = pd.DatetimeIndex(C.d)
    CA = np.asarray(B.F['CA'], float); V = np.asarray(B.F['VALID'], bool); CA = np.where(V, CA, np.nan)
    AMT = np.asarray(B.P['AMT'], float); Craw = np.asarray(B.P['C'], float)
    tr = np.nan_to_num(np.asarray(B.get('TAIEX_TR_RET'), float))
    rows = []
    for k, t in enumerate(C.rd):
        if t < 260 or t + 1 >= S.TEND or k + 1 >= len(C.rd) or C.rd[k + 1] + 1 >= S.TEND or d[t].year > 2024: continue
        P = S.cands(t, 'P0'); P = P[S.V[t + 1, P] & (S.OA[t + 1, P] > 0)]
        if len(P) < 20: continue
        p1 = C.exit_px(k + 1, P)
        with np.errstate(all='ignore'):
            fwd = p1 / S.OA[t + 1, P] - 1
        W = CA[t - 259:t + 1, P]; r = W[1:] / W[:-1] - 1
        with np.errstate(all='ignore'):
            ma = lambda n: np.nanmean(W[-n:], 0)
            f = {
                NAMES[0]: -S.W[t, P], NAMES[1]: W[-1] / np.nanmax(W[-250:], 0) - 1, NAMES[2]: W[-1] / np.nanmax(W[-20:], 0) - 1,
                NAMES[3]: W[-1] / ma(60) - 1, NAMES[4]: W[-1] / W[-21] - 1, NAMES[5]: W[-1] / W[-61] - 1, NAMES[6]: W[-1] / W[-121] - 1,
                NAMES[7]: ((ma(20) > ma(60)) & (ma(60) > ma(120))).astype(float), NAMES[8]: C.Tr[t, P].astype(float),
                NAMES[9]: np.nanstd(r[-20:], 0), NAMES[11]: np.nanmean(AMT[t - 4:t + 1, P], 0) / np.nanmean(AMT[t - 59:t + 1, P], 0),
                NAMES[12]: np.log(np.nanmean(AMT[t - 19:t + 1, P], 0) + 1), NAMES[14]: np.log(Craw[t, P])}
            x = tr[t - 59:t + 1]; R = r[-60:]; Rm = R - np.nanmean(R, 0)
            f[NAMES[10]] = np.nansum(Rm * (x - x.mean())[:, None], 0) / ((x - x.mean()) ** 2).sum()
            mo = d[t].to_period('M') - 1
            f[NAMES[13]] = C.R1.loc[mo].reindex(np.asarray(B.keys)[P].astype(str)).to_numpy(float) if mo in C.R1.index else np.full(len(P), np.nan)
        for i, j in enumerate(P):
            rows.append(dict(t=d[t], j=j, odd=C.odd[j], fwd=fwd[i], **{n: f[n][i] for n in NAMES}))
    D = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna(subset=['fwd'])
    D['ex'] = D.fwd - D.groupby('t').fwd.transform('mean'); D['wsel'] = D[NAMES[0]] > -20
    D['per'] = np.where(D.t.dt.year <= 2015, '2005–15', '2016–24')
    L = ['# M-289：營收創高池內 W%R50 的可替代因子與聯合因子（2005–2024 全樣本描述）\n']
    L.append(f"樣本：{D.t.nunique()} 個月、{len(D):,} 筆（池內平均每月 {len(D)/D.t.nunique():.0f} 檔；W%R50 < 20 平均 {D.groupby('t').wsel.sum().mean():.1f} 檔）。超額＝減池內等權平均。\n")
    # A 相關、B IC
    def monthly(g, fn): return g.groupby('t').apply(fn)
    res = {}
    for n in NAMES:
        rho = monthly(D, lambda g: sp(g[n].values, g[NAMES[0]].values)).mean()
        out = {'rho': rho}
        for per in ('2005–15', '2016–24'):
            q = D[D.per == per]; ic = monthly(q, lambda g: sp(g[n].values, g.ex.values)).dropna()
            # 偏 IC：對 W%R 排名迴歸殘差
            def pic(g):
                a = g[n].rank().values; b = g[NAMES[0]].rank().values; m = np.isfinite(a) & np.isfinite(b)
                if m.sum() < 15 or n == NAMES[0]: return np.nan
                bb = np.polyfit(b[m], a[m], 1); res_ = np.full(len(a), np.nan); res_[m] = a[m] - np.polyval(bb, b[m]); return sp(res_, g.ex.values)
            pc = monthly(q, pic).dropna()
            ici = monthly(q[q.wsel], lambda g: sp(g[n].values, g.ex.values)).dropna(); ico = monthly(q[~q.wsel], lambda g: sp(g[n].values, g.ex.values)).dropna()
            out[per] = dict(ic=ic.mean(), t=ic.mean() / ic.std() * np.sqrt(len(ic)), hit=(ic > 0).mean(), pic=pc.mean() if len(pc) else np.nan,
                            pt=pc.mean() / pc.std() * np.sqrt(len(pc)) if len(pc) > 2 else np.nan, ici=ici.mean(), ico=ico.mean())
        for odd, lab in ((True, 'odd'), (False, 'even')):
            q = D[(D.per == '2005–15') & (D.odd == odd)]; out[lab] = monthly(q, lambda g: sp(g[n].values, g.ex.values)).mean()
        res[n] = out
    L.append('\n## A／B：與 W%R50 的相關、單因子 IC、偏 IC（扣掉 W%R50 後）\n')
    L.append('| 因子 | 與 W%R50 相關 | IC 2005–15（t） | IC 2016–24（t） | 正 IC 月份 05–15／16–24 | 偏 IC 2005–15（t） | 偏 IC 2016–24（t） | 2005–15 奇／偶 IC | 分類 |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    cls = {}
    for n, o in res.items():
        a, b = o['2005–15'], o['2016–24']
        c = '（基準）' if n == NAMES[0] else ('替代' if abs(o['rho']) >= 0.5 else ('互補' if abs(o['rho']) < 0.3 and a['pic'] > 0 and b['pic'] > 0 and a['pt'] >= 2 and b['pt'] >= 2 else ''))
        cls[n] = c
        L.append(f"| {n} | {o['rho']:+.2f} | {a['ic']:+.3f}（{a['t']:+.1f}） | {b['ic']:+.3f}（{b['t']:+.1f}） | {a['hit']:.0%}／{b['hit']:.0%} | "
                 + (f"{a['pic']:+.3f}（{a['pt']:+.1f}） | {b['pic']:+.3f}（{b['pt']:+.1f}）" if n != NAMES[0] else '— | —') + f" | {o['odd']:+.3f}／{o['even']:+.3f} | {c} |")
    L.append('\n註：IC＝每月池內因子與超額報酬的排名相關平均；t＝平均／標準差×√月數。數值為正＝因子越大報酬越好。\n')
    # 條件 IC
    L.append('\n## D-②：條件 IC（在 W%R50 < 20 與 ≥ 20 子群內）\n')
    L.append('| 因子 | 2005–15 W<20 內 | W≥20 內 | 2016–24 W<20 內 | W≥20 內 |'); L.append('|---|---|---|---|---|')
    for n, o in res.items():
        if n == NAMES[0]: continue
        L.append(f"| {n} | {o['2005–15']['ici']:+.3f} | {o['2005–15']['ico']:+.3f} | {o['2016–24']['ici']:+.3f} | {o['2016–24']['ico']:+.3f} |")
    # 五分位
    L.append('\n## B：五分位（每月池內分 5 組；Q5＝因子最大）每月平均超額，與 Q1、Q5 的左尾／右尾率\n')
    L.append('| 因子 | 期間 | Q1 | Q2 | Q3 | Q4 | Q5 | Q5−Q1 | Q1 左尾／右尾 | Q5 左尾／右尾 |'); L.append('|---|---|---|---|---|---|---|---|---|---|')
    for n in NAMES:
        for per in ('2005–15', '2016–24'):
            q = D[D.per == per].copy(); q['g'] = q.groupby('t')[n].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) if s.notna().sum() >= 10 else np.nan)
            q = q.dropna(subset=['g']); m = q.groupby(['t', 'g']).ex.mean().unstack().mean()
            if len(m) < 5: continue
            tl = lambda g: f"{(q[q.g == g].fwd < LT).mean():.0%}／{(q[q.g == g].fwd > RT).mean():.0%}"
            L.append(f"| {n} | {per} | " + ' | '.join(f'{m[i]*100:+.2f}' for i in range(5)) + f" | {(m[4]-m[0])*100:+.2f} | {tl(0)} | {tl(4)} |")
    # C 替代
    L.append('\n## C：替代測試——每月取與 W%R50 < 20 同檔數的因子前段股票（不含成本的月報酬）\n')
    L.append('| 選法 | 期間 | 平均月報酬 | 中位數 | 左尾率 | 右尾率 | 與 W%R50<20 名單重疊 |'); L.append('|---|---|---|---|---|---|---|')
    for per in ('2005–15', '2016–24'):
        q = D[D.per == per]
        s = q[q.wsel]; L.append(f"| W%R50 < 20（X） | {per} | {s.groupby('t').fwd.mean().mean():+.2%} | {s.fwd.median():+.2%} | {(s.fwd < LT).mean():.1%} | {(s.fwd > RT).mean():.1%} | 100% |")
        L.append(f"| 池內全部 | {per} | {q.groupby('t').fwd.mean().mean():+.2%} | {q.fwd.median():+.2%} | {(q.fwd < LT).mean():.1%} | {(q.fwd > RT).mean():.1%} | — |")
        for n in NAMES[1:]:
            sg = 1 if (res[n]['2005–15']['ic'] + res[n]['2016–24']['ic']) >= 0 else -1; sel = []
            for t, g in q.groupby('t'):
                k = int(g.wsel.sum())
                if k == 0: continue
                gg = g.dropna(subset=[n]); top = gg.loc[(sg * gg[n]).rank(ascending=False, method='first') <= k]; sel.append((top, top.wsel.mean()))
            if not sel: continue
            z = pd.concat([a for a, _ in sel]); ov = np.mean([b for _, b in sel])
            L.append(f"| {n}{'（反向）' if sg < 0 else ''} | {per} | {z.groupby('t').fwd.mean().mean():+.2%} | {z.fwd.median():+.2%} | {(z.fwd < LT).mean():.1%} | {(z.fwd > RT).mean():.1%} | {ov:.0%} |")
    # D-③ 組合
    L.append('\n## D-③：W%R50 < 20 ∩ 因子在該子群前半 vs W%R50 < 20 全部（平均月報酬；左尾／右尾）\n')
    L.append('| 因子（取前半） | 2005–15 | 2016–24 |'); L.append('|---|---|---|')
    base = {per: D[(D.per == per) & D.wsel] for per in ('2005–15', '2016–24')}
    L.append('| W%R50 < 20 全部 | ' + ' | '.join(f"{b.groupby('t').fwd.mean().mean():+.2%}（{(b.fwd < LT).mean():.0%}／{(b.fwd > RT).mean():.0%}）" for b in base.values()) + ' |')
    for n in NAMES[1:]:
        sg = 1 if (res[n]['2005–15']['ic'] + res[n]['2016–24']['ic']) >= 0 else -1; cells = []
        for per, b in base.items():
            z = b.dropna(subset=[n]); z = z[(sg * z[n]) >= z.groupby('t')[n].transform(lambda s: (sg * s).median())]
            cells.append(f"{z.groupby('t').fwd.mean().mean():+.2%}（{(z.fwd < LT).mean():.0%}／{(z.fwd > RT).mean():.0%}）")
        L.append(f"| {n}{'（反向）' if sg < 0 else ''} | " + ' | '.join(cells) + ' |')
    sub = [n for n, c in cls.items() if c == '替代']; com = [n for n, c in cls.items() if c == '互補']
    head = f"替代因子：{'、'.join(sub) if sub else '無'}；互補因子：{'、'.join(com) if com else '無'}"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head)


if __name__ == '__main__':
    print(main()['summary'])
