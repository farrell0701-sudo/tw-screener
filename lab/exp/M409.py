# M-409／M-409B：T_ld 股池內 RSI 門檻（RSI14>70、RSI70>55/60/65）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M403 import nw, rsi

VAR = [('RSI14 > 70', 14, 70), ('RSI70 > 55', 70, 55), ('RSI70 > 60', 70, 60), ('RSI70 > 65', 70, 65)]


def main(parity=1, HI='2015-12-31', tag='M-409', only=None):
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); sid = np.asarray(B.sid).astype(str)
    par = np.array([s[-1].isdigit() and int(s[-1]) % 2 == parity for s in sid])
    fs = full.FullSim(engine.load_spec('x_dh5'), B); OA = fs.OA
    POOL = np.asarray(B.get('pool'), bool); CA = np.asarray(B.get('CAff'), np.float64); TLD = np.asarray(B.get('TLD'), np.float64)
    R = {14: rsi(CA, 14), 70: rsi(CA, 70)}
    with np.errstate(all='ignore'): VOL = pd.DataFrame(np.log(CA[1:] / CA[:-1])).rolling(20).std().to_numpy(); VOL = np.vstack([np.full((1, VOL.shape[1]), np.nan), VOL])
    vars_ = [v for v in VAR if only is None or v[0] in only]
    RD = [i for i in sorted(fs.rd) if pd.Timestamp('2005-02-01') <= d[i] <= pd.Timestamp(HI) and i + 61 < T]
    acc = {(v[0], g, h): [] for v in vars_ for g in ('in', 'out') for h in (20, 60)}; tails = {(v[0], g): [] for v in vars_ for g in ('in', 'out', 'lo_in', 'lo_out')}
    frac = {v[0]: [] for v in vars_}; cor = {k: [] for k in ('RSI14–T_ld', 'RSI70–T_ld', 'RSI14–波動', 'RSI70–波動', 'RSI14–RSI70')}; qs = {14: [], 70: []}
    for i in RD:
        m = POOL[i - 1] & par & (OA[i + 1] > 0)
        js = np.nonzero(m)[0]
        if len(js) < 10: continue
        X = {}
        for h in (20, 60):
            o = OA[i + 1 + h][js].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][js][bad]; r = o / OA[i + 1][js] - 1
            ok = np.isfinite(r); x = np.full(len(js), np.nan); x[ok] = r[ok] - r[ok].mean(); X[h] = x
        ok60 = np.isfinite(X[60]); p10, p90 = np.nanpercentile(X[60], [10, 90])
        r14, r70 = R[14][i - 1][js], R[70][i - 1][js]
        for nm, n, th in vars_:
            f = (R[n][i - 1][js] > th); g = np.isfinite(R[n][i - 1][js])
            frac[nm].append(f[g].mean() if g.any() else np.nan)
            for gname, s in (('in', f & g), ('out', ~f & g)):
                for h in (20, 60):
                    v = X[h][s]; v = v[np.isfinite(v)]; acc[(nm, gname, h)].append(v.mean() if len(v) else np.nan)
                v = X[60][s]; v = v[np.isfinite(v)]
                if len(v): tails[(nm, gname)].append((v < p10).mean()); tails[(nm, 'lo_' + gname)].append((v > p90).mean())
        df = pd.DataFrame({'r14': r14, 'r70': r70, 'tl': TLD[i - 1][js], 'vol': VOL[i - 1][js], 'y': X[60]}).dropna()
        if len(df) > 10:
            c = df.corr(method='spearman')
            cor['RSI14–T_ld'].append(c.loc['r14', 'tl']); cor['RSI70–T_ld'].append(c.loc['r70', 'tl']); cor['RSI14–波動'].append(c.loc['r14', 'vol'])
            cor['RSI70–波動'].append(c.loc['r70', 'vol']); cor['RSI14–RSI70'].append(c.loc['r14', 'r70'])
            for n, col in ((14, 'r14'), (70, 'r70')):
                q = df[col].rank(pct=True); qs[n].append(df.y[q > 0.8].mean() - df.y[q <= 0.2].mean())
    L = [f'# {tag}：T_ld 股池內 RSI 門檻（{"奇數" if parity else "偶數"}代碼 2005-02～{HI[:7]}，{len(RD)} 個月；超額＝減同日池內平均）\n',
         '| 條件 | 符合比例 | 符合 20 日 | 不符 20 日 | 符合 60 日 | 不符 60 日 | 差（60 日，t） | 左尾 符合／不符 | 右尾 符合／不符 | 提名 |', '|' + '---|' * 10]
    nom = {}
    for nm, n, th in vars_:
        a = np.array(acc[(nm, 'in', 60)]); b = np.array(acc[(nm, 'out', 60)]); ok = np.isfinite(a) & np.isfinite(b); dm, dt = nw(a[ok] - b[ok])
        li, lo = np.mean(tails[(nm, 'in')]), np.mean(tails[(nm, 'out')]); ri, ro = np.mean(tails[(nm, 'lo_in')]), np.mean(tails[(nm, 'lo_out')]); fr = np.nanmean(frac[nm])
        nom[nm] = dm >= 0.015 and dt >= 2 and li - lo <= 0.01 and 0.2 <= fr <= 0.8
        L.append(f'| {nm} | {fr:.0%} | {np.nanmean(acc[(nm, "in", 20)]):+.2%} | {np.nanmean(acc[(nm, "out", 20)]):+.2%} | {np.nanmean(a):+.2%} | {np.nanmean(b):+.2%} | {dm:+.2%}（{dt:.1f}） | {li:.1%}／{lo:.1%} | {ri:.1%}／{ro:.1%} | {"✓" if nom[nm] else "—"} |')
    r70n = [k for k in nom if k.startswith('RSI70') and nom[k]]
    plateau = len(r70n) >= 2 or tag != 'M-409'
    final = [k for k in nom if nom[k] and (k.startswith('RSI14') or plateau)]
    L.append(f'\nRSI70 高原：{len(r70n)}／3 個門檻提名 → {"成立" if len(r70n) >= 2 else "不成立"}（M-409 判準）\n')
    L.append('## 描述\n- 池內截面相關（Spearman 平均）：' + '、'.join(f'{k} {np.nanmean(v):+.2f}' for k, v in cor.items()))
    L.append(f'- 排序前 1/5 − 後 1/5（60 日）：RSI14 {nw(qs[14])[0]:+.2%}（t {nw(qs[14])[1]:.1f}）、RSI70 {nw(qs[70])[0]:+.2%}（t {nw(qs[70])[1]:.1f}）')
    head = ('提名：' + '、'.join(final)) if final else '四個變體都不提名'
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
