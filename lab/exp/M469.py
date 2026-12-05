# M-469／M-469B：X 選股中近期出現竭盡缺口（成熟趨勢中的向上跳空）者的後續表現。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup, xsel
from M403 import nw


def adj_ohlc(B):
    V = np.asarray(B.F['VALID'], bool)
    H = np.where(V, np.asarray(B.F['HA'], np.float64), np.nan); L = np.where(V, np.asarray(B.F['LA'], np.float64), np.nan)
    C = np.where(V, np.asarray(B.F['CA'], np.float64), np.nan); O = np.where(V, np.asarray(B.F['OA'], np.float64), np.nan)
    pc = pd.DataFrame(C).ffill().shift(1).to_numpy()
    tr = np.nanmax(np.stack([H - L, np.abs(H - pc), np.abs(L - pc)]), axis=0)
    atr = pd.DataFrame(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    return O, H, L, C, tr, atr, V


def gaps(B):
    O, H, L, C, tr, atr, V = adj_ohlc(B)
    Cf = pd.DataFrame(C).ffill()
    e10, e30, e52 = (Cf.ewm(span=s, adjust=False).mean().to_numpy() for s in (10, 30, 52))
    up = (e10 > e30) & (e30 > e52)
    mat = np.zeros_like(C); 
    for t in range(1, len(C)): mat[t] = np.where(up[t], mat[t - 1] + 1, 0)
    ph = pd.DataFrame(H).shift(1).to_numpy()
    with np.errstate(invalid='ignore'): g = V & (L > ph) & ((L - ph) >= 0.30 * atr)
    return g, g & (mat >= 16)


def main(parity=1, HI='2015-12-31', tag='M-469'):
    B, d, fs = setup(); T = len(d); sid = np.asarray(B.sid).astype(str); U, OA = fs.U, fs.OA
    par = np.array([s[-1].isdigit() and int(s[-1]) % 2 == parity for s in sid]); CA = np.asarray(B.get('CAff'), np.float64)
    G, EX = gaps(B)
    res = {}
    for W in (5, 10):
        rows = []
        for i in sorted(fs.rd):
            if not (pd.Timestamp('2005-02-01') <= d[i] <= pd.Timestamp(HI)) or i + 61 >= T: continue
            js = np.nonzero(xsel(B, fs, i) & par & (OA[i + 1] > 0))[0]
            if len(js) < 3: continue
            ex = EX[i - W:i][:, js].any(axis=0); anyg = G[i - W:i][:, js].any(axis=0)
            rec = dict(t=d[i], frac=ex.mean(), fany=anyg.mean())
            for h in (20, 60):
                o = OA[i + 1 + h].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][bad]
                with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
                ok = U[i] & (OA[i + 1] > 0) & np.isfinite(r); x = r - r[ok].mean()
                if h == 60: p10, p90 = np.percentile(x[ok], [10, 90])
                for g, s in (('ex', ex), ('ot', ~ex), ('any', anyg), ('nog', ~anyg)):
                    v = x[js[s]]; v = v[np.isfinite(v)]; rec[f'{g}{h}'] = v.mean() if len(v) else np.nan
                    if h == 60: rec[f'{g}L'] = (v < p10).mean() if len(v) else np.nan; rec[f'{g}R'] = (v > p90).mean() if len(v) else np.nan
            rows.append(rec)
        res[W] = pd.DataFrame(rows)
    L = [f'# {tag}：X 選股中近期竭盡缺口（{"奇數" if parity else "偶數"}代碼 2005-02～{HI[:7]}；超額＝減同日 U 平均）\n',
         '| 回看 | 竭盡比例 | 任何向上缺口比例 | 竭盡 20／60 日 | 其他 20／60 日 | 差 60 日（t） | 左尾 竭盡／其他 | 右尾 竭盡／其他 | 對照：有缺口 − 無缺口 60 日 | 提名 |', '|' + '---|' * 10]
    nom = []
    for W, D in res.items():
        dd = (D.ex60 - D.ot60).dropna(); m, t = nw(dd); dg = (D.any60 - D.nog60).dropna(); mg, tg = nw(dg)
        le, lo, re, ro = D.exL.mean(), D.otL.mean(), D.exR.mean(), D.otR.mean(); fr = D.frac.mean()
        ok = m <= -0.015 and t <= -2 and le - lo >= 0.01 and ro - re <= 0.01 and 0.05 <= fr <= 0.5
        if ok: nom.append(f'回看 {W} 日')
        L.append(f'| {W} 日 | {fr:.0%} | {D.fany.mean():.0%} | {D.ex20.mean():+.2%}／{D.ex60.mean():+.2%} | {D.ot20.mean():+.2%}／{D.ot60.mean():+.2%} | {m:+.2%}（{t:.1f}） | {le:.1%}／{lo:.1%} | {re:.1%}／{ro:.1%} | {mg:+.2%}（{tg:.1f}） | {"✓" if ok else "—"} |')
    head = ('提名：' + '、'.join(nom)) if nom else '兩個變體都不提名'
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
