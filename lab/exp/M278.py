# M-278：使用者 K 線盲測——40 筆 X 進場（20 強／20 弱，種子 278）。產生圖資料與答案表（答案表只存快取、摘要只放 SHA-256）。
# 執行：python lab/core/run.py M-278            （出題）
#       M278_REVEAL="好:1,2,...;差:3,4,..." python lab/core/run.py M-278 --rerun   （揭曉）
import sys, os, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M272

ND, NW = 120, 104


def build():
    C = M272.Ctx(); S, d, B = C.S, C.d, C.B
    Z, _ = M272.collect(C, C.odd, 2005, 2024); Z = Z[Z.g == 'X'].dropna(subset=['e1', 'e6']).copy()
    Z = Z[Z.e1 != 0]
    rng = np.random.default_rng(278)
    s = Z[Z.e1 > 0].iloc[rng.choice((Z.e1 > 0).sum(), 20, replace=False)]
    w = Z[Z.e1 < 0].iloc[rng.choice((Z.e1 < 0).sum(), 20, replace=False)]
    P = pd.concat([s, w]).iloc[rng.permutation(40)].reset_index(drop=True)
    OA, HA, LA, CA = (np.asarray(B.F[k], np.float64) for k in ('OA', 'HA', 'LA', 'CA'))
    VO = np.asarray(B.P['V'], np.float64); VAL = np.asarray(B.F['VALID'], bool)
    charts, key = [], []
    for n, r in P.iterrows():
        t = d.get_loc(r.t); j = int(r.j); c0 = CA[t, j]
        lo = max(0, t - 560); ix = np.arange(lo, t + 1); ok = VAL[ix, j] & np.isfinite(CA[ix, j])
        df = pd.DataFrame(dict(o=OA[ix, j], h=HA[ix, j], l=LA[ix, j], c=CA[ix, j], v=VO[ix, j]), index=d[ix])[ok]
        rel = lambda x: np.round((x / c0 - 1) * 100, 2)
        ma20 = df.c.rolling(20).mean(); ma60 = df.c.rolling(60).mean(); dd = df.iloc[-ND:]
        daily = [[float(rel(a)), float(rel(b)), float(rel(cc)), float(rel(e)), float(v)] for a, b, cc, e, v in zip(dd.o, dd.h, dd.l, dd.c, dd.v)]
        wk = df.groupby(df.index.to_period('W')).agg(o=('o', 'first'), h=('h', 'max'), l=('l', 'min'), c=('c', 'last'), v=('v', 'sum'))
        wm10 = wk.c.rolling(10).mean(); wm20 = wk.c.rolling(20).mean(); ww = wk.iloc[-NW:]
        weekly = [[float(rel(a)), float(rel(b)), float(rel(cc)), float(rel(e)), float(v)] for a, b, cc, e, v in zip(ww.o, ww.h, ww.l, ww.c, ww.v)]
        f = lambda s_: [None if not np.isfinite(x) else float(rel(x)) for x in s_]
        charts.append(dict(id=n + 1, daily=daily, ma20=f(ma20.iloc[-ND:]), ma60=f(ma60.iloc[-ND:]),
                           weekly=weekly, wma10=f(wm10.iloc[-NW:]), wma20=f(wm20.iloc[-NW:])))
        key.append(dict(id=n + 1, code=str(B.keys[j]), date=f'{r.t:%Y-%m-%d}', e1=round(float(r.e1), 4), e6=round(float(r.e6), 4), r1=round(float(r.r1), 4)))
    ks = json.dumps(key, ensure_ascii=False, sort_keys=True)
    return charts, key, hashlib.sha256(ks.encode()).hexdigest()


def main():
    charts, key, h = build()
    (LAB / 'cache' / 'M278_charts.json').write_text(json.dumps(charts), encoding='utf-8')
    (LAB / 'cache' / 'M278_key.json').write_text(json.dumps(key, ensure_ascii=False), encoding='utf-8')
    rev = os.environ.get('M278_REVEAL')
    L = ['# M-278：使用者 K 線盲測（40 筆 X 進場，奇數代碼 2005–2024，種子 278）\n',
         f'- 答案表 SHA-256：`{h}`（答案表不入庫；揭曉時重跑核對）\n']
    if not rev:
        L.insert(1, '**結論：已出題，待使用者作答**\n')
        return dict(summary='\n'.join(L) + '\n', headline='已出題，待作答', series={}, n_variants=0)
    K = pd.DataFrame(key).set_index('id'); parts = dict(p.split(':') for p in rev.split(';') if ':' in p)
    good = [int(x) for x in parts.get('好', '').split(',') if x.strip()]; bad = [int(x) for x in parts.get('差', '').split(',') if x.strip()]
    from scipy.stats import binom
    rng = np.random.default_rng(2780); res = {}
    L.append(f'- 使用者作答：較好 {sorted(good)}；較差 {sorted(bad)}\n')
    L.append('| 組 | 筆數 | 強勢比例 | 二項 p | 1 個月超額平均 − 全體 | 置換 p | 6 個月超額平均 − 全體 | 置換 p |'); L.append('|---|---|---|---|---|---|---|---|')
    for nm, ids, sgn in (('較好', good, 1), ('較差', bad, -1)):
        if not ids: continue
        g = K.loc[ids]; k = len(ids); hit = int(((g.e1 > 0) if sgn > 0 else (g.e1 < 0)).sum())
        pb = float(binom.sf(hit - 1, k, 0.5))
        out = []
        for col in ('e1', 'e6'):
            dlt = g[col].mean() - K[col].mean()
            perm = np.array([K[col].values[rng.choice(40, k, replace=False)].mean() - K[col].mean() for _ in range(10000)])
            out += [dlt, float((perm >= dlt).mean()) if sgn > 0 else float((perm <= dlt).mean())]
        res[nm] = (hit / k, pb, out[1])
        L.append(f'| {nm} | {k} | {(g.e1 > 0).mean():.0%} | {pb:.3f}（{"強" if sgn > 0 else "弱"}命中 {hit}／{k}） | {out[0] * 100:+.2f}pt | {out[1]:.3f} | {out[2] * 100:+.2f}pt | {out[3]:.3f} |')
    hr, pb, pp = res.get('較好', (0, 1, 1))
    J = '能挑出較好的' if hr >= 0.65 and pb < 0.10 and pp < 0.10 else ('有跡象，需更多樣本' if (pb < 0.10) != (pp < 0.10) else '無法挑出')
    L.append('\n## 答案表\n'); L.append('| # | 代碼 | 換股日 | 1 個月超額 | 6 個月超額 | 1 個月原始報酬 | 使用者 |'); L.append('|---|---|---|---|---|---|---|')
    for i, r in K.iterrows():
        L.append(f'| {i} | {r.code} | {r.date} | {r.e1 * 100:+.1f}pt | {r.e6 * 100:+.1f}pt | {r.r1 * 100:+.1f}% | {"較好" if i in good else "較差" if i in bad else ""} |')
    L.insert(1, f'**結論：{J}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=J, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
