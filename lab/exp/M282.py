# M-282：X 持股中當月沒賺錢的股票，這一個月怎麼走（描述性；全部代碼 2005–2024）。
# 執行：python lab/core/run.py M-282
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M272, M266
from M271 import auc


def main():
    C = M272.Ctx(); S, d, B = C.S, C.d, C.B; OA, Cf, V = S.OA, S.Cf, S.V
    rd = list(S.rd); CO = M266.cohorts(S); nxt = {}
    for k, (t, c, i0, i1) in enumerate(CO): nxt[t] = CO[k + 1] if k + 1 < len(CO) else None
    rows = []
    with np.errstate(all='ignore'):
        for (t, c, i0, i1) in CO:
            if d[t].year > 2024 or i1 >= S.TEND or len(c) == 0: continue
            u = np.nonzero(C.U[t] & V[i0] & (OA[i0] > 0))[0]
            okb = V[i1, u] & (OA[i1, u] > 0); ub = np.nanmean(np.where(okb, OA[i1, u], Cf[i1 - 1, u]) / OA[i0, u] - 1)
            p0 = OA[i0, c]; ok = V[i1, c] & (OA[i1, c] > 0); p1 = np.where(ok, OA[i1, c], Cf[i1 - 1, c]); r = p1 / p0 - 1
            path = Cf[i0:i1, c] / p0 - 1; n = path.shape[0]
            mfe = np.nanmax(path, 0); mae = np.nanmin(path, 0)
            dmfe = np.nanargmax(np.where(np.isfinite(path), path, -9), 0) + 1; dmae = np.nanargmin(np.where(np.isfinite(path), path, 9), 0) + 1
            above = np.nanmean(path > 0, 0); d5 = path[min(4, n - 1)]
            nx = nxt[t]; inn = np.isin(c, nx[1]) if nx is not None else np.zeros(len(c), bool)
            if nx is not None and nx[3] < S.TEND:
                j0, j1 = nx[2], nx[3]; q0 = np.where(V[j0, c] & (OA[j0, c] > 0), OA[j0, c], np.nan)
                q1 = np.where(V[j1, c] & (OA[j1, c] > 0), OA[j1, c], Cf[j1 - 1, c]); rn = q1 / q0 - 1
                uu = np.nonzero(C.U[nx[0]] & V[j0] & (OA[j0] > 0))[0]
                okn = V[j1, uu] & (OA[j1, uu] > 0); ubn = np.nanmean(np.where(okn, OA[j1, uu], Cf[j1 - 1, uu]) / OA[j0, uu] - 1)
            else: rn = np.full(len(c), np.nan); ubn = np.nan
            rows.append(pd.DataFrame(dict(t=d[t], r=r, ex=r - ub, mfe=mfe, mae=mae, dmfe=dmfe, dmae=dmae, n=n, above=above, d5=d5,
                                          inn=inn, rn=rn, exn=rn - ubn, bear=bool(C.s2[t - 1]))))
    Z = pd.concat(rows, ignore_index=True)
    Z['grp'] = np.select([Z.r > 0, Z.r > -0.05, Z.r > -0.15], ['獲利', '小虧（0～−5%）', '中虧（−5～−15%）'], '大虧（≤ −15%）')
    Z['shape'] = np.select([(Z.r <= 0) & (Z.mfe >= 0.05), (Z.r <= -0.05) & (Z.mfe < 0.02)], ['先漲後跌', '一路下跌'], '震盪')
    L = ['# M-282：X 持股中當月沒賺錢的股票，這一個月怎麼走（全部代碼 2005–2024；未扣成本）\n']
    lo = Z[Z.r <= 0]
    L.append(f'- X 持股月 {len(Z):,} 筆；虧損（≤ 0）{len(lo):,} 筆（{len(lo) / len(Z):.0%}）\n')
    L.append('## 一、各組月內路徑（中位數）\n')
    L.append('| 組 | 筆數 | 月報酬 | 相對 U 超額 | 最大浮盈 | 浮盈高點在第幾天 | 最大浮虧 | 浮虧低點在第幾天 | 收盤高於進場價的天數比例 | 第 5 天報酬 | 下月仍在 X | 下月報酬 | 下月超額 |')
    L.append('|' + '---|' * 13)
    for g in ('獲利', '小虧（0～−5%）', '中虧（−5～−15%）', '大虧（≤ −15%）'):
        x = Z[Z.grp == g]
        L.append(f'| {g} | {len(x):,} | {x.r.median():+.1%} | {x.ex.median():+.1%} | {x.mfe.median():+.1%} | {x.dmfe.median():.0f}／{x.n.median():.0f} | {x.mae.median():+.1%} | {x.dmae.median():.0f} | '
                 f'{x.above.median():.0%} | {x.d5.median():+.1%} | {x.inn.mean():.0%} | {x.rn.median():+.1%}（平均 {x.rn.mean():+.1%}） | {x.exn.mean():+.1%} |')
    L.append('\n註：下月報酬與超額是該股下一個月的表現（不論是否仍在 X）；下月超額取平均。\n')
    L.append('## 二、虧損股的路徑型態\n')
    L.append('| 型態 | 占虧損股 | 月報酬中位數 | 最大浮盈中位數 | 下月報酬平均 | 下月仍在 X |'); L.append('|---|---|---|---|---|---|')
    for s in ('先漲後跌', '一路下跌', '震盪'):
        x = lo[lo['shape'] == s]
        L.append(f'| {s} | {len(x) / len(lo):.0%} | {x.r.median():+.1%} | {x.mfe.median():+.1%} | {x.rn.mean():+.1%} | {x.inn.mean():.0%} |')
    sh = lo['shape'].value_counts(normalize=True)
    J1 = '主要是先漲後跌' if sh.get('先漲後跌', 0) >= 0.5 else ('主要是一路下跌' if sh.get('一路下跌', 0) >= 0.5 else '混合')
    L.append(f'\n- 判讀：**{J1}**')
    L.append(f'- 虧損股中，月內曾浮盈 ≥ +10% 的比例 {(lo.mfe >= 0.10).mean():.0%}；獲利股中曾浮虧 ≤ −10% 的比例 {(Z[Z.r > 0].mae <= -0.10).mean():.0%}')
    a = auc((Z.r > 0).to_numpy(), Z.d5.to_numpy())
    J2 = '第一週可辨識' if a >= 0.65 else '第一週難辨識'
    L.append(f'\n## 三、第一週能不能看出來\n\n- 第 5 天報酬區分最終獲利／虧損的 AUC {a:.2f} → **{J2}**（第 5 天報酬是月報酬的一部分，屬機械相關）')
    q = pd.qcut(Z.d5, 5, labels=False)
    L.append('- 第 5 天報酬五分位（1＝最差）的最終月報酬中位數：' + '、'.join(f'Q{i + 1} {Z[q == i].r.median():+.1%}（虧損比例 {(Z[q == i].r <= 0).mean():.0%}；第 5 天之後的報酬中位數 {((1 + Z[q == i].r) / (1 + Z[q == i].d5) - 1).median():+.1%}）' for i in range(5)))
    L.append('\n## 四、大盤狀態\n')
    for nm, m in (('S2 多頭換股月', ~Z.bear), ('S2 空頭換股月', Z.bear)):
        x = Z[m]; xl = x[x.r <= 0]; s_ = xl['shape'].value_counts(normalize=True)
        L.append(f"- {nm}：虧損比例 {(x.r <= 0).mean():.0%}；虧損股中先漲後跌 {s_.get('先漲後跌', 0):.0%}、一路下跌 {s_.get('一路下跌', 0):.0%}；虧損股下月報酬平均 {xl.rn.mean():+.1%}")
    head = f'虧損 {len(lo) / len(Z):.0%}；{J1}（先漲後跌 {sh.get("先漲後跌", 0):.0%}、一路下跌 {sh.get("一路下跌", 0):.0%}）；{J2}（AUC {a:.2f}）'
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
