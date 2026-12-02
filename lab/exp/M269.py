# M-269：營收創高的 T_ld 股空頭易跌，是否因為已經漲多？進池時與 X 選入時距 200 日低點的漲幅（描述性；2005–2024）。
# 執行：python lab/core/run.py M-269
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L165, M263, M264
from L165 import END


def q(x):
    x = pd.Series(x).dropna()
    return f'{x.median():+.0%}（{x.quantile(.25):+.0%}～{x.quantile(.75):+.0%}）' if len(x) else '—'


def main():
    B = Base(); S = L165.P1c(B); d = B.dates
    _, U, pool = M264.sig_arrays(B)
    CA = pd.DataFrame(np.asarray(B.F['CA'], np.float64))
    lo = CA.rolling(200, min_periods=100).min().to_numpy(); C = CA.to_numpy()
    with np.errstate(all='ignore'): RU = C / lo - 1
    s2 = np.asarray(B.get('BEAR_BULLLINE'), bool)
    rd = np.array(S.rd); t0 = d.searchsorted(pd.Timestamp('2005-01-01')); TE = S.TEND
    Rmask = np.zeros(U.shape, bool)
    for k, t in enumerate(rd):
        t1 = rd[k + 1] if k + 1 < len(rd) else TE
        Rmask[t:t1, S.R[t]] = True

    def since_low(i, j):
        w = C[max(0, i - 199):i + 1, j]
        return len(w) - 1 - int(np.nanargmin(w)) if np.isfinite(w).any() else np.nan

    L = ['# M-269：營收創高的 T_ld 股空頭易跌，是否因為已經漲多？（2005–2024）\n']
    L.append('漲幅＝還原收盤 ÷ 前 200 個交易日（含當日）最低收盤 − 1；表內為中位數（四分位）。\n')
    # 1. 進池事件
    ent = pool[t0:TE] & ~pool[t0 - 1:TE - 1]; ti, jj = np.nonzero(ent); ti = ti + t0
    E1 = pd.DataFrame(dict(t=ti, j=jj, ru=RU[ti, jj], R=Rmask[ti, jj], bear=s2[ti - 1]))
    E1['sl'] = [since_low(i, j) for i, j in zip(ti, jj)]
    L.append('## 1. 進入 T_ld 池當天的漲幅\n')
    L.append('| 組 | 事件數 | 距 200 日低點漲幅 | 距低點天數（中位數） |'); L.append('|---|---|---|---|')
    for nm, g in (('全部', E1), ('營收創高（R 成員）', E1[E1.R]), ('非 R', E1[~E1.R]),
                  ('R 成員｜多空點多頭', E1[E1.R & ~E1.bear]), ('R 成員｜多空點空頭', E1[E1.R & E1.bear]),
                  ('非 R｜多空點多頭', E1[~E1.R & ~E1.bear]), ('非 R｜多空點空頭', E1[~E1.R & E1.bear])):
        L.append(f'| {nm} | {len(g):,} | {q(g.ru)} | {g.sl.median():.0f} |')
    # 2. X 選入時
    rows = []
    for t in rd:
        if t < t0 or t >= TE: continue
        c = S.cands(t, 20.0); r = S.R[t]; pm = np.nonzero(pool[t])[0]
        for nm, idx in (('X 候選', c), ('營收池 R 全體', r), ('T_ld 池全體', pm), ('X ∩ T_ld 池', c[pool[t, c]]), ('X 不在池', c[~pool[t, c]])):
            for j in idx: rows.append((t, nm, RU[t, j], bool(s2[t - 1])))
    X2 = pd.DataFrame(rows, columns=['t', 'g', 'ru', 'bear'])
    L.append('\n## 2. 換股日（X 選入時）的漲幅\n')
    L.append('| 組 | 持股月筆數 | 全部 | 多空點多頭換股 | 多空點空頭換股 |'); L.append('|---|---|---|---|---|')
    for nm in ('X 候選', 'X ∩ T_ld 池', 'X 不在池', '營收池 R 全體', 'T_ld 池全體'):
        g = X2[X2.g == nm]; L.append(f'| {nm} | {len(g):,} | {q(g.ru)} | {q(g[~g.bear].ru)} | {q(g[g.bear].ru)} |')
    # 3. 解釋力：10 段空頭型
    l165 = M263.load_l165(); DD = l165.loc[:END].index; s1 = pd.Series(np.asarray(B.get('BELOW200'), bool), index=d).loc[DD]
    E = M263.episodes(l165.loc[:END]); Cf = S.Cf
    L.append('\n## 3. 解釋力：空頭型段前高日的 T_ld 池成員（成員固定、等權，前高 → 谷底）\n')
    L.append('| 段 | R 檔數／池 | R 漲幅 | 非 R 漲幅 | R 漲幅池內百分位中位數 | 漲幅 vs 段內報酬 Spearman | 原差（R − 非 R） | 控制漲幅三分位後差 |'); L.append('|---|---|---|---|---|---|---|---|')
    hits = 0; raws, ctrls = [], []
    for e in E:
        bf = s1.loc[e['peak']:e['trough']].mean()
        if bf < 0.5: continue
        a, b = d.get_loc(e['peak']), d.get_loc(e['trough'])
        t = rd[rd <= a].max(); Rm = np.zeros(B.N, bool); Rm[S.R[t]] = True
        m = pool[a] & (Cf[a] > 0) & np.isfinite(RU[a])
        j = np.nonzero(m)[0]; ret = Cf[b, j] / Cf[a, j] - 1; ru = RU[a, j]; rr = Rm[j]
        pc = pd.Series(ru).rank(pct=True).to_numpy()
        raw = ret[rr].mean() - ret[~rr].mean()
        ter = np.minimum((pc * 3 - 1e-9).astype(int), 2); diffs = []
        for k in range(3):
            s = ter == k
            if (s & rr).sum() >= 2 and (s & ~rr).sum() >= 2: diffs.append(ret[s & rr].mean() - ret[s & ~rr].mean())
        ctrl = np.mean(diffs) if diffs else np.nan
        med = np.median(pc[rr]); hits += med >= 0.60; raws.append(raw); ctrls.append(ctrl)
        L.append(f"| {e['peak']:%Y-%m} | {rr.sum()}／{len(j)} | {np.median(ru[rr]):+.0%} | {np.median(ru[~rr]):+.0%} | {med:.2f} | {spearmanr(ru, ret).statistic:+.2f} | {raw:+.1%} | {ctrl:+.1%} |")
    rawm, ctm = np.nanmean(raws), np.nanmean(ctrls); shrink = 1 - ctm / rawm if rawm != 0 else np.nan
    n = len(raws)
    J = '主要因漲多' if hits >= 0.7 * n and shrink >= 0.5 else ('部分因漲多' if 0.2 <= shrink < 0.5 else '不是因漲多')
    L.append(f'\n- (i) R 成員漲幅百分位中位數 ≥ 0.60 的段：{hits}／{n}；(ii) 平均原差 {rawm:+.1%} → 控制漲幅後 {ctm:+.1%}，縮小 {shrink:.0%} → **{J}**')
    head = f'{J}（(i) {hits}／{n} 段、(ii) 縮小 {shrink:.0%}）；進池時漲幅中位數 R {E1[E1.R].ru.median():+.0%}／非 R {E1[~E1.R].ru.median():+.0%}；X 選入時 {X2[X2.g == "X 候選"].ru.median():+.0%}'
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
