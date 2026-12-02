# M-265：L-165 回撤期間正報酬個股的共通點（L-165 持股與全市場分開；描述性；到 2024-12-31）。
# 執行：python lab/core/run.py M-265
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L165, M263, M264, M120
from L165 import END

POST = 40
FN = {'F1': 'T_ld', 'F2': '成交額（規模）', 'F3': '前 60 日報酬', 'F4': 'W%R50（貼高）', 'F5': 'ATR%（波動）',
      'F6': '120 日 beta', 'F7': 'R4 營收創高', 'F8': 'R1 單月年增'}


def main():
    B = Base(); S = L165.P1c(B); d = B.dates
    Tr, U, _ = M264.sig_arrays(B)
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.nan_to_num(np.asarray(B.get('CAff'), np.float64))
    V = np.asarray(B.F['VALID'], bool); ATRP = np.asarray(B.F['ATR'], np.float64) / CA
    AMT = np.asarray(B.F['AMT20V'], np.float64)
    trr = np.nan_to_num(np.asarray(B.get('TAIEX_TR_RET'), np.float64))
    with np.errstate(all='ignore'):
        R = np.full(CA.shape, np.nan); R[1:] = CA[1:] / CA[:-1] - 1
    R[1:][~(V[1:] & V[:-1])] = np.nan
    RF = M120.rev_factors(); R4, R1 = RF['R4 營收創高'], RF['R1 單月年增']
    for X in (R4, R1): X.columns = X.columns.astype(str)
    ind = B.P['meta']['industry'].fillna('?').to_numpy()

    def pct(x, i):
        m = U[i] & np.isfinite(x)
        out = np.full(B.N, np.nan); out[m] = pd.Series(x[m]).rank(pct=True).to_numpy(); return out

    cacheF = {}
    def feats(i):
        if i in cacheF: return cacheF[i]
        with np.errstate(all='ignore'):
            r60 = CA[i] / CA[i - 60] - 1 if i >= 60 else np.full(B.N, np.nan)
            w = R[i - 119:i + 1]; m = trr[i - 119:i + 1]; ok = np.isfinite(w)
            mm = np.where(ok, m[:, None], np.nan); n = ok.sum(0)
            cov = np.nansum((w - np.nanmean(w, 0)) * (mm - np.nanmean(mm, 0)), 0) / np.maximum(n - 1, 1)
            var = np.nanvar(mm, 0, ddof=1); beta = np.where(n >= 60, cov / var, np.nan)
        mo = d[i].to_period('M') - (1 if d[i].day > 10 else 2)
        r4 = R4.loc[mo].reindex(B.keys).to_numpy(np.float64) if mo in R4.index else np.full(B.N, np.nan)
        r1 = R1.loc[mo].reindex(B.keys).to_numpy(np.float64) if mo in R1.index else np.full(B.N, np.nan)
        f = {'F1': pct(Tr[i].astype(np.float64), i), 'F2': pct(AMT[i], i), 'F3': pct(r60, i), 'F4': pct(S.W[i].astype(np.float64), i),
             'F5': pct(ATRP[i], i), 'F6': pct(beta, i), 'F7': pct(r4, i), 'F8': pct(r1, i)}
        cacheF[i] = f; return f

    # 回撤段（沿用 M-263）
    l165 = M263.load_l165(); D = l165.loc[:END].index
    s1 = pd.Series(np.asarray(B.get('BELOW200'), bool), index=d).loc[D]
    E = M263.episodes(l165.loc[:END])
    for e in E:
        a, b = d.get_loc(e['peak']), d.get_loc(e['trough']); e['a'], e['b'] = a, b
        bf = s1.loc[e['peak']:e['trough']].mean()
        e['typ'] = '空頭型' if bf >= 0.5 else ('多頭中回檔' if bf < 0.2 else '混合')
        e['k'] = f"{e['peak']:%Y-%m}"
    TEND = S.TEND
    def post(j, b):
        hi = min(b + POST, TEND - 1); return Cf[hi, j] / Cf[b, j] - 1 if Cf[b, j] > 0 else np.nan

    # 全市場樣本
    rows = []
    for e in E:
        a, b = e['a'], e['b']; c = np.nonzero(U[a] & V[a] & (Cf[a] > 0))[0]
        f = feats(a); ret = Cf[b, c] / Cf[a, c] - 1
        hi = min(b + POST, TEND - 1); po = np.where(Cf[b, c] > 0, Cf[hi, c] / np.where(Cf[b, c] > 0, Cf[b, c], 1) - 1, np.nan)
        df = pd.DataFrame({k: v[c] for k, v in f.items()}); df['ret'] = ret; df['post'] = po; df['ind'] = ind[c]
        df['ep'] = e['k']; df['typ'] = e['typ']; rows.append(df)
    MK = pd.concat(rows, ignore_index=True)
    # L-165 樣本
    rd = [t for t in S.rd if t + 1 < TEND]; rows = []
    for k, t in enumerate(rd):
        c = S.cands(t, 20.0); i0 = t + 1; i1 = rd[k + 1] + 1 if k + 1 < len(rd) else TEND - 1
        c = c[V[i0, c] & (S.OA[i0, c] > 0)]
        for e in E:
            lo, hi = max(i0, e['a']), min(i1, e['b'])
            if hi - lo < 3 or len(c) == 0: continue
            f = feats(lo); ok = Cf[lo, c] > 0; cc = c[ok]
            df = pd.DataFrame({kk: v[cc] for kk, v in f.items()}); df['ret'] = Cf[hi, cc] / Cf[lo, cc] - 1
            df['post'] = [post(j, e['b']) for j in cc]; df['ind'] = ind[cc]; df['new'] = i0 > e['a']
            df['ep'] = e['k']; df['typ'] = e['typ']; df['code'] = B.keys[cc]; rows.append(df)
    LK = pd.concat(rows, ignore_index=True)

    F = list(FN)
    L = ['# M-265：回撤期間正報酬個股的共通點（L-165 持股與全市場分開；2005–2024）\n']
    L.append('特徵皆為起點當日 U 內百分位（0＝最低、1＝最高）；差＝正報酬組中位數 − 負報酬組中位數。產業為現行分類（只作觀察）。\n')
    J = {}

    def feat_table(X, who, boot=False):
        out = []; X = X.copy(); X['win'] = X.ret > 0
        L.append(f'| 特徵 | 合併差 | 空頭型差 | 多頭中回檔差 | 混合差 | 逐段同向 | ' + ('段抽樣 90% 區間 | ' if boot else '') + '判讀 |')
        L.append('|' + '---|' * (8 if boot else 7))
        for f_ in F:
            g = X.dropna(subset=[f_])
            dif = lambda h: h[h.win][f_].median() - h[~h.win][f_].median()
            dd = dif(g); bytyp = [dif(g[g.typ == t]) if (g[g.typ == t].win.sum() > 0 and (~g[g.typ == t].win).sum() > 0) else np.nan for t in ('空頭型', '多頭中回檔', '混合')]
            per = []
            for ep, h in g.groupby('ep'):
                if h.win.sum() >= (10 if not boot else 1) and (~h.win).sum() >= (10 if not boot else 1): per.append(dif(h))
            per = np.array(per); same = float((np.sign(per) == np.sign(dd)).mean()) if len(per) else np.nan
            cell_b = ''
            if boot:
                eps = g.ep.unique(); rng = np.random.default_rng(265); bs = []
                grp = {k: h for k, h in g.groupby('ep')}
                for _ in range(2000):
                    hh = pd.concat([grp[x] for x in rng.choice(eps, len(eps))]); bs.append(dif(hh))
                lo_, hi_ = np.nanpercentile(bs, [5, 95]); ok = abs(dd) >= 0.10 and (lo_ > 0 or hi_ < 0)
                cell_b = f'{lo_:+.2f}～{hi_:+.2f} | '
            else:
                ok = abs(dd) >= 0.10 and same >= 0.70
            jud = ('共通點（' + ('偏高' if dd > 0 else '偏低') + '）') if ok else '—'
            if ok: out.append(f'{FN[f_]}{"偏高" if dd > 0 else "偏低"}')
            L.append(f'| {f_} {FN[f_]} | {dd:+.2f} | ' + ' | '.join(f'{x:+.2f}' if np.isfinite(x) else '—' for x in bytyp)
                     + f' | {same:.0%}（{len(per)} 段） | ' + cell_b + f'{jud} |')
        return out

    # ---- 全市場 ----
    MK['win'] = MK.ret > 0
    L.append('## 一、全市場（每段前高日在 U 內的股票）\n')
    L.append(f'- 樣本 {len(MK):,} 筆（{len(E)} 段）；正報酬比例 {MK.win.mean():.0%}。各類型：' + '、'.join(f'{t} {MK[MK.typ == t].win.mean():.0%}' for t in ('空頭型', '多頭中回檔', '混合')))
    L.append('- 各段正報酬比例：' + '、'.join(f'{k} {h.win.mean():.0%}' for k, h in MK.groupby('ep', sort=False)) + '\n')
    J['MK'] = feat_table(MK, 'MK')
    L.append('\n### 各特徵五分位的正報酬比例（全市場，合併）\n')
    L.append('| 特徵 | 最低 1 | 2 | 3 | 4 | 最高 5 |'); L.append('|---|---|---|---|---|---|')
    for f_ in F:
        g = MK.dropna(subset=[f_]); q = np.minimum((g[f_] * 5 - 1e-9).astype(int), 4)
        wr = g.groupby(q).win.mean(); L.append(f'| {FN[f_]} | ' + ' | '.join(f'{wr.get(i, np.nan):.0%}' for i in range(5)) + ' |')
    # 產業
    L.append('\n### 產業（全市場；現行分類）\n')
    base = MK.win.mean(); epw = MK.groupby('ep').win.mean()
    IR = []
    for nm, g in MK.groupby('ind'):
        if nm == '?' or len(g) < 30: continue
        per = [(h.win.mean() > epw[ep]) for ep, h in g.groupby('ep') if len(h) >= 3]
        IR.append((nm, len(g), g.win.mean(), np.mean(per) if per else np.nan, len(per)))
    IR = pd.DataFrame(IR, columns=['ind', 'n', 'wr', 'above', 'neps']).sort_values('wr', ascending=False)
    L.append(f'全體正報酬比例 {base:.0%}；門檻 2 倍＝{2 * base:.0%}。\n')
    L.append('| 產業 | 筆數 | 正報酬比例 | 高於該段整體的段比例 |'); L.append('|---|---|---|---|')
    for _, r in pd.concat([IR.head(8), IR.tail(5)]).iterrows():
        L.append(f'| {r.ind} | {r.n} | {r.wr:.0%} | {r.above:.0%}（{r.neps} 段） |')
    hit = IR[(IR.wr >= 2 * base) & (IR.above >= 0.6)].ind.tolist()
    J['ind'] = hit
    L.append(f'\n- 判讀：**' + ('共通產業：' + '、'.join(hit) if hit else '沒有產業同時達到 2 倍與 60% 段') + '**')
    # 谷底後
    pw, pl = MK[MK.win].post.median(), MK[~MK.win].post.median()
    J['post_mk'] = '抗跌者隨後落後' if pw - pl <= -0.03 else ('抗跌者隨後領先' if pw - pl >= 0.03 else '無差別')
    L.append(f'\n### 谷底後 {POST} 個交易日（全市場）\n')
    L.append(f'- 正報酬組中位數 {pw:+.1%}、負報酬組 {pl:+.1%}（差 {pw - pl:+.1%}）→ **{J["post_mk"]}**')
    L.append('- 分類型：' + '、'.join(f'{t} {MK[(MK.typ == t) & MK.win].post.median():+.1%} vs {MK[(MK.typ == t) & ~MK.win].post.median():+.1%}' for t in ('空頭型', '多頭中回檔', '混合')))
    # 漲幅很大的正報酬者（≥ +20%）
    big = MK[MK.ret >= 0.20]
    L.append(f'- 段內漲 ≥ 20% 的股票：{len(big)} 筆（{len(big) / len(MK):.1%}）；谷底後 {POST} 日中位數 {big.post.median():+.1%}')
    # 羅吉斯迴歸
    try:
        from sklearn.linear_model import LogisticRegression
        g = MK.dropna(subset=F); Xz = (g[F] - g[F].mean()) / g[F].std()
        lr = LogisticRegression(max_iter=1000).fit(Xz, g.win)
        L.append(f'\n### 多變量羅吉斯迴歸（全市場，{len(g):,} 筆；標準化係數，觀察用）\n')
        L.append('| ' + ' | '.join(FN[f] for f in F) + ' |'); L.append('|' + '---|' * len(F))
        L.append('| ' + ' | '.join(f'{c:+.2f}' for c in lr.coef_[0]) + ' |')
        for t in ('空頭型', '多頭中回檔'):
            gg = g[g.typ == t]; Xt = (gg[F] - gg[F].mean()) / gg[F].std(); lr2 = LogisticRegression(max_iter=1000).fit(Xt, gg.win)
            L.append(f'| ' + ' | '.join(f'{c:+.2f}' for c in lr2.coef_[0]) + f' |（{t}）')
    except Exception as ex:
        L.append(f'\n（羅吉斯迴歸略過：{ex}）')

    # ---- L-165 ----
    LK['win'] = LK.ret > 0
    L.append('\n## 二、L-165 持股（固定名單 × 回撤段重疊期間）\n')
    L.append(f'- 樣本 {len(LK):,} 筆（{LK.ep.nunique()} 段、{LK.code.nunique()} 檔）；正報酬 {int(LK.win.sum())} 筆（{LK.win.mean():.0%}）。各類型：' +
             '、'.join(f'{t} {LK[LK.typ == t].win.mean():.0%}（{int(LK[LK.typ == t].win.sum())}／{(LK.typ == t).sum()}）' for t in ('空頭型', '多頭中回檔', '混合')))
    L.append('- 各段正報酬筆數／持股筆數：' + '、'.join(f'{k} {int(h.win.sum())}／{len(h)}' for k, h in LK.groupby('ep', sort=False)) + '\n')
    J['LK'] = feat_table(LK, 'LK', boot=True)
    nw, nl = LK[LK.new].win.mean(), LK[~LK.new].win.mean()
    L.append(f'\n- 段中新名單（買進日在前高之後）正報酬比例 {nw:.0%}（{int(LK.new.sum())} 筆） vs 前高前就持有 {nl:.0%}（{int((~LK.new).sum())} 筆）')
    L.append('- 注意：段中新名單的重疊期較短，正報酬比例會受持有天數影響。')
    pw2, pl2 = LK[LK.win].post.median(), LK[~LK.win].post.median()
    J['post_lk'] = '抗跌者隨後落後' if pw2 - pl2 <= -0.03 else ('抗跌者隨後領先' if pw2 - pl2 >= 0.03 else '無差別')
    L.append(f'- 谷底後 {POST} 日：正報酬組 {pw2:+.1%}、負報酬組 {pl2:+.1%}（差 {pw2 - pl2:+.1%}）→ **{J["post_lk"]}**')
    L.append('\n### L-165 正報酬持股的產業（次數；現行分類）\n')
    ic = LK[LK.win].ind.value_counts(); ia = LK.ind.value_counts()
    L.append('| 產業 | 正報酬筆數 | 全部持股筆數 | 正報酬比例 |'); L.append('|---|---|---|---|')
    for nm in ic.index[:10]: L.append(f'| {nm} | {ic[nm]} | {ia[nm]} | {ic[nm] / ia[nm]:.0%} |')
    L.append(f'\n### L-165 正報酬持股前 15 名（報酬）\n')
    L.append('| 段 | 代碼 | 產業 | 段內報酬 | 谷底後 40 日 | T_ld | 規模 | beta | R4 | 段中新名單 |'); L.append('|---|---|---|---|---|---|---|---|---|---|')
    for _, r in LK[LK.win].sort_values('ret', ascending=False).head(15).iterrows():
        L.append(f'| {r.ep} | {r.code} | {r.ind} | {r.ret:+.1%} | {r.post:+.1%} | {r.F1:.2f} | {r.F2:.2f} | {r.F6:.2f} | {r.F7:.2f} | {"是" if r.new else "否"} |')

    head = (f"全市場共通點：{'、'.join(J['MK']) or '無'}；產業：{'、'.join(J['ind']) or '無'}；谷底後 {J['post_mk']}。"
            f"L-165 共通點：{'、'.join(J['LK']) or '無'}；谷底後 {J['post_lk']}")
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
