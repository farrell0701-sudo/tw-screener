# M-271：進入 T_ld 池與進入 X 之前，有沒有能提早區分的訊號（描述性；奇數代碼 2005–2024；用未來資訊標記）。
# 執行：python lab/core/run.py M-271
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L165, M264, M120

H = 20
FN = {'tld': 'T_ld 百分位', 'dtld': 'ΔT_ld（10 日）', 'r20': '20 日報酬', 'r60': '60 日報酬', 'wr': 'W%R50（貼高）',
      'atrp': 'ATR%（波動）', 'atrc': 'ATR 收縮（今 ÷ 20 日前）', 'vol': '成交額放大（20 日 ÷ 近 120 日）', 'amt': '成交額規模',
      'ru': '距 200 日低點漲幅', 'r4': 'R4 營收創高', 'r1': 'R1 單月年增', 'r3': 'R3 年增加速'}


def auc(y, x):
    m = np.isfinite(x); y, x = y[m], x[m]; n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = pd.Series(x).rank().to_numpy(); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    B = Base(); S = L165.P1c(B); d = B.dates
    Tr, U, pool = M264.sig_arrays(B)
    CA = np.asarray(B.F['CA'], np.float64); Cf = S.Cf; ATR = np.asarray(B.F['ATR'], np.float64)
    AMT = np.asarray(B.F['AMT20V'], np.float64)
    lo = pd.DataFrame(CA).rolling(200, min_periods=100).min().to_numpy()
    RF = M120.rev_factors(); REV = {}
    for k, nm in (('r4', 'R4 營收創高'), ('r1', 'R1 單月年增'), ('r3', 'R3 年增加速')):
        X = RF[nm]; X.columns = X.columns.astype(str); REV[k] = X
    odd = np.array([str(k)[-1].isdigit() and int(str(k)[-1]) % 2 == 1 for k in B.keys])
    s2 = np.asarray(B.get('BEAR_BULLLINE'), bool)
    rd = [t for t in S.rd if d[t] >= pd.Timestamp('2005-01-01') and t + 2 * H + 1 < S.TEND]
    PR, XR = [], []
    with np.errstate(all='ignore'):
        for k, t in enumerate(rd):
            base = U[t] & odd
            def P(x, m): out = np.full(B.N, np.nan); mm = m & np.isfinite(x); out[mm] = pd.Series(x[mm]).rank(pct=True).to_numpy(); return out
            tldU = P(Tr[t].astype(float), U[t])
            mo = d[t].to_period('M') - 1
            raw = {'tld': Tr[t].astype(float), 'dtld': Tr[t].astype(float) - Tr[t - 10].astype(float), 'r20': CA[t] / CA[t - 20] - 1, 'r60': CA[t] / CA[t - 60] - 1,
                   'wr': S.W[t].astype(float), 'atrp': ATR[t] / CA[t], 'atrc': ATR[t] / ATR[t - 20],
                   'vol': AMT[t] / np.nanmean(AMT[[t - 20 * i for i in range(6)]], 0), 'amt': AMT[t], 'ru': CA[t] / lo[t] - 1}
            for kk, X in REV.items(): raw[kk] = X.loc[mo].reindex(B.keys).to_numpy(np.float64) if mo in X.index else np.full(B.N, np.nan)
            # T_ld 池
            m = base & ~pool[t]; j = np.nonzero(m)[0]
            fut = pool[t + 1:t + H + 1][:, j]; y = fut.any(0); first = np.where(y, fut.argmax(0) + t + 1, t + H)
            fp = {kk: P(v, m)[j] for kk, v in raw.items()}; fp['tldU'] = tldU[j]
            pre = Cf[first, j] / np.where(Cf[t, j] > 0, Cf[t, j], np.nan) - 1
            post = Cf[np.minimum(first + H, S.TEND - 1), j] / np.where(Cf[first, j] > 0, Cf[first, j], np.nan) - 1
            PR.append(pd.DataFrame(dict(t=d[t], y=y, pre=pre, post=post, bear=s2[t - 1], **fp)))
            # X
            nxt = S.rd[S.rd.index(t) + 1] if S.rd.index(t) + 1 < len(S.rd) else None
            if nxt is None or nxt >= S.TEND: continue
            cx = np.zeros(B.N, bool); cx[S.cands(t, 20.0)] = True; cn = np.zeros(B.N, bool); cn[S.cands(nxt, 20.0)] = True
            m = base & ~cx; j = np.nonzero(m)[0]; y = cn[j]
            fp = {kk: P(v, m)[j] for kk, v in raw.items()}; fp['tldU'] = tldU[j]
            n2 = S.rd[S.rd.index(nxt) + 1] if S.rd.index(nxt) + 1 < len(S.rd) else S.TEND - 1
            pre = Cf[nxt, j] / np.where(Cf[t, j] > 0, Cf[t, j], np.nan) - 1
            post = Cf[min(n2, S.TEND - 1), j] / np.where(Cf[nxt, j] > 0, Cf[nxt, j], np.nan) - 1
            XR.append(pd.DataFrame(dict(t=d[t], y=y, pre=pre, post=post, bear=s2[t - 1], inR=np.isin(j, S.R[t]), **fp)))
    PR = pd.concat(PR, ignore_index=True); XR = pd.concat(XR, ignore_index=True)
    L = ['# M-271：進入 T_ld 池與進入 X 之前的提早訊號（奇數代碼 2005–2024；用未來資訊標記）\n']
    L.append('AUC＝隨機抽一檔「會進入」與一檔「不會進入」，前者特徵較高的機率（0.5＝無區分力；< 0.5＝特徵越低越會進入）。特徵為當日樣本內百分位。\n')
    J = {}

    def table(Z, name, obvious):
        y = Z.y.to_numpy(); base = y.mean()
        L.append(f'## {name}\n'); L.append(f'- 樣本 {len(Z):,} 筆（{Z.t.nunique()} 個月）；進入率 {base:.1%}\n')
        L.append('| 特徵 | 合併 AUC | 逐月 AUC>0.5 比例 | 逐月 AUC 中位數 | 最高十分位進入率 ÷ 基準 | 最低十分位 ÷ 基準 | |'); L.append('|---|---|---|---|---|---|---|')
        good = []
        for f in FN:
            x = Z[f].to_numpy(); A = auc(y, x)
            pm = Z.groupby('t').apply(lambda g: auc(g.y.to_numpy(), g[f].to_numpy())).dropna()
            dir_ = 1 if A >= 0.5 else -1
            share = float(((pm - 0.5) * dir_ > 0).mean())
            top = Z[Z[f] >= 0.9].y.mean() / base; bot = Z[Z[f] <= 0.1].y.mean() / base
            strong = max(A, 1 - A) >= 0.60 and share >= 0.70
            tag = ('顯然' if f in obvious else ('✓ 訊號' if strong else ''))
            if strong and f not in obvious: good.append(f'{FN[f]}（{"高" if dir_ > 0 else "低"}，AUC {A:.2f}）')
            L.append(f'| {FN[f]} | {A:.2f} | {share:.0%} | {pm.median():.2f} | {top:.1f} | {bot:.1f} | {tag} |')
        return good

    def logit(Z, feats, name):
        try:
            from sklearn.linear_model import LogisticRegression
        except Exception as ex: L.append(f'（迴歸略過：{ex}）'); return
        tr = Z[Z.t.dt.year <= 2014]; te = Z[Z.t.dt.year >= 2015]
        f = lambda Q: Q[feats].fillna(0.5).to_numpy()
        lr = LogisticRegression(max_iter=2000).fit(f(tr), tr.y)
        a_tr = auc(tr.y.to_numpy(), lr.decision_function(f(tr))); a_te = auc(te.y.to_numpy(), lr.decision_function(f(te)))
        L.append(f'- 羅吉斯迴歸（{name}）：訓練 2005–14 AUC {a_tr:.2f} → 測試 2015–24 AUC {a_te:.2f}；係數 ' + '、'.join(f'{FN[k]} {c:+.1f}' for k, c in zip(feats, lr.coef_[0])))

    def prize(Z, name, lab_pre, lab_post):
        g1, g0 = Z[Z.y], Z[~Z.y]
        L.append(f'\n- {name}：進入者 {lab_pre} 中位數 {g1.pre.median():+.1%}（未進入者同期 {g0.pre.median():+.1%}）；{lab_post} 中位數 {g1.post.median():+.1%}（未進入者 {g0.post.median():+.1%}）')

    allf = list(FN)
    # T_ld 池
    J['pool_all'] = table(PR, f'一、T_ld 池：t 日不在池 → {H} 日內進池（全部）', {'tld'})
    prize(PR, '提早的好處與代價', f'觀察日 → 進池日漲幅', f'進池後 {H} 日')
    cand = PR[(PR.tldU >= 0.70) & (PR.tldU < 0.90)]
    J['pool_cand'] = table(cand, '一 b、T_ld 池候補區（T_ld 百分位 0.70～0.90）', {'tld'})
    prize(cand, '候補區', '觀察日 → 進池日漲幅', f'進池後 {H} 日')
    L.append(''); logit(cand, allf, '候補區，全部特徵'); logit(cand, [f for f in allf if f != 'tld'], '候補區，不含 T_ld')
    L.append('\n- 分大盤：候補區進池率 多頭 ' + f'{cand[~cand.bear].y.mean():.1%}、空頭 {cand[cand.bear].y.mean():.1%}')
    # X
    J['x'] = table(XR, '二、X：t 日不在 X → 下個換股日在 X', {'r4', 'wr'})
    prize(XR, '提早的好處與代價', '觀察日 → 下個換股日漲幅', '下個換股日起持有一個月')
    L.append(f'\n- 進入 X 者中，觀察日已在營收池 R 的比例 {XR[XR.y].inR.mean():.0%}（全樣本 {XR.inR.mean():.0%}）')
    xr = XR[~XR.inR]
    J['x_notR'] = table(xr, '二 b、X：觀察日不在營收池者（要靠下月營收才能進）', {'r4', 'wr'})
    L.append(''); logit(XR, allf, 'X，全部特徵'); logit(XR, [f for f in allf if f not in ('r4', 'wr')], 'X，不含 R4、W%R50')
    head = ('T_ld 候補區提早訊號：' + ('、'.join(J['pool_cand']) or '無') + '；X 提早訊號：' + ('、'.join(J['x']) or '無'))
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
