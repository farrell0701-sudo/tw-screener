# M-274：X 中「中長期優勢股」與「短期強勢、長期弱勢股」在價格變動上的差異（描述性；奇數代碼 2005–2024）。
# 執行：python lab/core/run.py M-274
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M272, M120
from M271 import auc

F0 = {'ru': '距 200 日低點漲幅', 'dlow': '距 200 日低點天數', 'h250': '收盤 ÷ 250 日最高', 'r20': '20 日報酬', 'r60': '60 日報酬',
      'r120': '120 日報酬', 'ma200': '收盤 ÷ 200 日均線', 'tld': 'T_ld 百分位', 'wr': 'W%R50（低＝貼高）', 'atrp': 'ATR%（波動）',
      'atrc': 'ATR 收縮', 'vol': '成交額放大', 'amt': '成交額規模', 'mdd60': '前 60 日最大回撤', 'nX': '過去 12 次曾在 X 次數',
      'rv4': 'R4 營收創高', 'rv1': 'R1 單月年增'}
F1 = {'m1ret': '第一個月報酬', 'm1mdd': '月內最大回撤', 'm1pos': '月底收盤 ÷ 月內最高', 'm1wr': '月底 W%R50', 'm1dtld': '第一個月 ΔT_ld',
      'm1vol': '第一個月成交額 ÷ 選入前', 'stillX': '下一換股日仍在 X'}


def main():
    C = M272.Ctx(); S, d, B = C.S, C.d, C.B
    Z, _ = M272.collect(C, C.odd, 2005, 2024); Z = Z[(Z.g == 'X')].dropna(subset=['e1', 'e6']).copy()
    CA = np.asarray(B.F['CA'], np.float64); HA = np.asarray(B.F['HA'], np.float64); ATR = np.asarray(B.F['ATR'], np.float64)
    AMT = np.asarray(B.F['AMT20V'], np.float64); Tr = C.Tr; Cf, OA = S.Cf, S.OA
    RF = M120.rev_factors(); REV = {}
    for k_, nm in (('rv4', 'R4 營收創高'), ('rv1', 'R1 單月年增')):
        X = RF[nm]; X.columns = X.columns.astype(str); REV[k_] = X
    kidx = {d[t]: k for k, t in enumerate(C.rd)}; candset = {}
    def cs(k):
        if k not in candset: candset[k] = set(S.cands(C.rd[k], 20.0).tolist())
        return candset[k]
    feats = []
    with np.errstate(all='ignore'):
        for t_date, g in Z.groupby('t'):
            k = kidx[t_date]; t = C.rd[k]; j = g.j.to_numpy(); i0 = t + 1; i1 = C.rd[k + 1]
            w = CA[t - 199:t + 1, j]; lo = np.nanmin(w, 0); dlow = 199 - np.nanargmin(np.where(np.isfinite(w), w, np.inf), 0)
            tp = C.pct(Tr[t].astype(np.float64), t)
            mo = t_date.to_period('M') - 1
            f = dict(ru=CA[t, j] / lo - 1, dlow=dlow.astype(float), h250=CA[t, j] / np.nanmax(HA[t - 249:t + 1, j], 0),
                     r20=CA[t, j] / CA[t - 20, j] - 1, r60=CA[t, j] / CA[t - 60, j] - 1, r120=CA[t, j] / CA[t - 120, j] - 1,
                     ma200=CA[t, j] / np.nanmean(w, 0), tld=tp[j], wr=S.W[t, j].astype(float), atrp=ATR[t, j] / CA[t, j],
                     atrc=ATR[t, j] / ATR[t - 20, j], vol=AMT[t, j] / np.nanmean(AMT[[t - 20 * i for i in range(6)]][:, j], 0), amt=AMT[t, j])
            w60 = CA[t - 59:t + 1, j]; f['mdd60'] = np.nanmin(w60 / np.fmax.accumulate(np.nan_to_num(w60), 0) - 1, 0)
            f['nX'] = np.array([sum(jj in cs(kk) for kk in range(max(0, k - 12), k)) for jj in j], float)
            for kk, X in REV.items(): f[kk] = X.loc[mo].reindex(B.keys[j]).to_numpy(np.float64) if mo in X.index else np.full(len(j), np.nan)
            p = Cf[i0:i1 + 1, j]; p0 = OA[i0, j]
            path = np.vstack([p0[None, :], p]); f['m1ret'] = Cf[i1, j] / p0 - 1
            f['m1mdd'] = np.nanmin(path / np.fmax.accumulate(np.nan_to_num(path), 0) - 1, 0)
            f['m1pos'] = Cf[i1, j] / np.nanmax(HA[i0:i1 + 1, j], 0); f['m1wr'] = S.W[i1, j].astype(float)
            f['m1dtld'] = Tr[i1, j].astype(float) - Tr[t, j].astype(float); f['m1vol'] = AMT[i1, j] / AMT[t, j]
            f['stillX'] = np.array([jj in cs(k + 1) for jj in j], float)
            feats.append(pd.DataFrame(f, index=g.index))
    Z = Z.join(pd.concat(feats)); Z['yr'] = Z.t.dt.year
    Z['grp'] = np.select([(Z.e1 > 0) & (Z.e6 > 0), (Z.e1 > 0) & (Z.e6 < 0), (Z.e1 <= 0) & (Z.e6 > 0)], ['A', 'B', 'C'], 'D')
    AB = Z[Z.grp.isin(['A', 'B'])].copy(); y = (AB.grp == 'A').to_numpy()
    L = ['# M-274：X 中「中長期優勢（A）」vs「短期強勢、長期弱勢（B）」的價格變動差異（奇數代碼 2005–2024）\n']
    L.append('A＝1 個月超額 > 0 且 6 個月超額 > 0；B＝1 個月超額 > 0 且 6 個月超額 < 0。AUC > 0.5＝A 的特徵值較高。\n')
    cnt = Z.grp.value_counts()
    L.append(f'- 樣本 {len(Z):,} 筆：A {cnt.get("A", 0)}、B {cnt.get("B", 0)}、C（1 個月弱、6 個月強）{cnt.get("C", 0)}、D（兩者皆弱）{cnt.get("D", 0)}')
    L.append(f'- 6 個月超額中位數：A {Z[Z.grp == "A"].e6.median() * 100:+.1f}pt、B {Z[Z.grp == "B"].e6.median() * 100:+.1f}pt；1 個月超額中位數：A {Z[Z.grp == "A"].e1.median() * 100:+.1f}pt、B {Z[Z.grp == "B"].e1.median() * 100:+.1f}pt\n')
    terc = pd.qcut(AB.m1ret, 3, labels=False)
    sig = []

    def tab(F, ctrl):
        L.append('| 特徵 | A 中位數 | B 中位數 | AUC | 逐年同向 | ' + ('控制第一個月報酬後 AUC | ' if ctrl else '') + '判讀 |')
        L.append('|' + '---|' * (7 if ctrl else 6))
        for f, nm in F.items():
            x = AB[f].to_numpy(dtype=float); A_ = auc(y, x); dir_ = np.sign(A_ - 0.5)
            yrs = [np.sign(np.nanmedian(g[g.grp == 'A'][f]) - np.nanmedian(g[g.grp == 'B'][f])) == dir_ for _, g in AB.groupby('yr')
                   if (g.grp == 'A').sum() >= 10 and (g.grp == 'B').sum() >= 10]
            sh = np.mean(yrs) if yrs else np.nan
            ok = (A_ >= 0.58 or A_ <= 0.42) and sh >= 0.7; cell = ''
            if ctrl:
                ca = np.nanmean([auc(y[terc == q], x[terc == q]) for q in range(3)])
                ok = ok and (ca >= 0.56 or ca <= 0.44); cell = f'{ca:.2f} | '
            if ok: sig.append(f'{nm}（A {"較高" if dir_ > 0 else "較低"}，AUC {A_:.2f}）')
            fmt = (lambda v: f'{v:.2f}') if f not in ('r20', 'r60', 'r120', 'ru', 'mdd60', 'm1ret', 'm1mdd') else (lambda v: f'{v:+.1%}')
            L.append(f'| {nm} | {fmt(np.nanmedian(AB[AB.grp == "A"][f]))} | {fmt(np.nanmedian(AB[AB.grp == "B"][f]))} | {A_:.2f} | {sh:.0%}（{len(yrs)} 年） | {cell}{"✓ 顯著" if ok else ""} |')
    L.append('## 一、選入時（t 日收盤可知）\n'); tab(F0, False)
    L.append('\n## 二、第一個月內（下一換股日收盤可知）\n'); tab(F1, True)
    # 仍在 X 的分組
    L.append('\n### 依下一換股日是否仍在 X（全部 X 樣本，含 C、D）\n')
    L.append('| 組 | 筆數 | 6 個月超額平均 | 中位數 | 2～6 個月超額平均（6 個月 − 1 個月） |'); L.append('|---|---|---|---|---|')
    for nm, g in (('仍在 X', Z[Z.stillX == 1]), ('不在 X', Z[Z.stillX == 0])):
        L.append(f'| {nm} | {len(g):,} | {g.e6.mean() * 100:+.2f}pt | {g.e6.median() * 100:+.2f}pt | {(g.e6 - g.e1).mean() * 100:+.2f}pt |')
    # 迴歸
    try:
        from sklearn.linear_model import LogisticRegression
        for nm, fs in (('選入時特徵', list(F0)), ('選入時＋第一個月', list(F0) + list(F1))):
            tr = AB[AB.yr <= 2014]; te = AB[AB.yr >= 2015]
            mu, sd = tr[fs].median(), tr[fs].std()
            prep = lambda Q: ((Q[fs].fillna(mu) - mu) / sd).clip(-5, 5).to_numpy()
            lr = LogisticRegression(max_iter=3000).fit(prep(tr), tr.grp == 'A')
            L.append(f'\n- 羅吉斯迴歸（{nm}）：訓練 2005–14 AUC {auc((tr.grp == "A").to_numpy(), lr.decision_function(prep(tr))):.2f} → 測試 2015–24 AUC {auc((te.grp == "A").to_numpy(), lr.decision_function(prep(te))):.2f}')
    except Exception as ex:
        L.append(f'（迴歸略過：{ex}）')
    head = '顯著差異：' + ('、'.join(sig) if sig else '無')
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
