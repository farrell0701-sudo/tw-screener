# M-283：X 賺錢股持有中最大跌多少，能否用跌幅門檻與賠錢股分開（描述性；全部代碼 2005–2024）。
# 執行：python lab/core/run.py M-283
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M272, M266

KS = (0.03, 0.05, 0.07, 0.10, 0.15); SC = 0.00385


def collect(C, H):
    S, d = C.S, C.d; OA, Cf, V = S.OA, S.Cf, S.V; rd = C.rd; rows = []
    with np.errstate(all='ignore'):
        for k, t in enumerate(rd):
            if d[t].year > 2024 or k + H >= len(rd): continue
            i0, i1 = t + 1, rd[k + H] + 1
            if i1 >= S.TEND: continue
            c = S.cands(t, 20.0); c = c[V[i0, c] & (OA[i0, c] > 0)]
            if len(c) == 0: continue
            p0 = OA[i0, c]; ok = V[i1, c] & (OA[i1, c] > 0); p1 = np.where(ok, OA[i1, c], Cf[i1 - 1, c]); r = p1 / p0 - 1
            P = Cf[i0:i1, c] / p0                                # 收盤／進場價
            run = np.fmax.accumulate(np.vstack([np.ones(len(c)), np.nan_to_num(P, nan=0)]), 0)[1:]
            mae = np.nanmin(P, 0) - 1; mdd = np.nanmin(P / run, 0) - 1
            rec = dict(r=r, mae=mae, mdd=mdd)
            for kk in KS:
                for nm, hit in (('A', P <= 1 - kk), ('B', P / run <= 1 - kk)):
                    fi = np.where(hit.any(0), hit.argmax(0), -1); rs = r.copy(); rem = np.full(len(c), np.nan)
                    for q in np.nonzero(fi >= 0)[0]:
                        ix = i0 + fi[q] + 1
                        if ix >= i1: continue
                        j = c[q]; px = OA[ix, j] if (V[ix, j] and OA[ix, j] > 0) else Cf[ix, j]
                        rs[q] = px / p0[q] - 1 - SC; rem[q] = p1[q] / px - 1
                    rec[f'{nm}{kk}'] = rs; rec[f'{nm}{kk}_rem'] = rem
            rows.append(pd.DataFrame(rec))
    return pd.concat(rows, ignore_index=True)


def main():
    C = M272.Ctx(); L = ['# M-283：X 賺錢股持有中最大跌幅，能否與賠錢股分開（全部代碼 2005–2024；未扣成本，停損方扣一次賣出成本 0.385%）\n']
    J = {}
    for H, hn in ((1, '持有 1 個月（X 原規則）'), (6, '持有 6 個月（參考）')):
        Z = collect(C, H); win = Z.r > 0
        L.append(f'## {hn}\n'); L.append(f'- 部位 {len(Z):,} 筆；成功（> 0）{win.mean():.0%}\n')
        L.append('| 指標 | 組 | 10% | 25% | 中位數 | 75% | 90% |'); L.append('|---|---|---|---|---|---|---|')
        for col, cn in (('mae', '自進場價最大跌幅'), ('mdd', '自持有期高點最大回落')):
            for g, m in (('成功股', win), ('失敗股', ~win)):
                q = Z[m][col].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
                L.append(f'| {cn} | {g} | ' + ' | '.join(f'{v:.1%}' for v in q) + ' |')
        L.append('\n| 門檻 | 成功股觸發 | 失敗股觸發 | 比值 | 觸發者若續抱的剩餘報酬（平均） | 被觸發者中最終 ≥ +20% 的比例 | 平均報酬 有停損／無停損 | 差 |')
        L.append('|---|---|---|---|---|---|---|---|')
        base = Z.r.mean(); good = []
        for nm, lab in (('A', '自進場價跌破 −'), ('B', '自高點回落 ')):
            for kk in KS:
                col = f'{nm}{kk}'; hit = Z[f'{col}_rem'].notna()
                hw, hl = hit[win].mean(), hit[~win].mean(); ratio = hl / hw if hw > 0 else np.inf
                m = Z[col].mean(); big = (Z[hit].r >= 0.20).mean() if hit.any() else np.nan
                if ratio >= 3 and m >= base: good.append(f'{nm}{kk:.0%}')
                L.append(f'| {lab}{kk:.0%} | {hw:.1%} | {hl:.1%} | {ratio:.1f} | {Z[f"{col}_rem"].mean():+.1%} | {big:.1%} | {m:+.2%}／{base:+.2%} | {(m - base) * 100:+.2f}pt |')
        anyratio = any((Z[f'{nm}{kk}_rem'].notna()[~win].mean() / max(Z[f'{nm}{kk}_rem'].notna()[win].mean(), 1e-9)) >= 3 for nm in 'AB' for kk in KS)
        J[H] = ('能拉開差距且有益：' + '、'.join(good)) if good else ('能拉開但無益' if anyratio else '拉不開')
        L.append(f'\n- 判讀（{hn}）：**{J[H]}**\n')
    head = f'1 個月：{J[1]}；6 個月：{J[6]}'
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
