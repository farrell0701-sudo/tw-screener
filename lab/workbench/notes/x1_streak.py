# 觀察（奇數）：X1 主候選——連續入選（續抱）vs 新進 vs 剛被剔除（賣掉）的下一期表現
import sys
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd
from data import Base
import engine, full
from M469 import adj_ohlc
B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
odd = pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 1).to_numpy()
END = pd.Timestamp('2024-08-31')
OA, HA, LA, CC, _a, _b, _c = adj_ohlc(B); OAf = pd.DataFrame(OA).ffill().to_numpy()
U = np.asarray(B.get('U'), bool) & np.asarray(B.F['VALID'], bool)
xs = full.FullSim(engine.load_spec('x_dh5'), B); rd = [t for t in xs.rd if d[t] <= END]
R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64)
L = {t: set(xs.lists(t)) for t in rd}
streak = {}; rows = []
for a, t in enumerate(rd[:-1]):
    t1 = rd[a + 1]; prev = L[rd[a - 1]] if a else set()
    ns = {j: streak.get(j, 0) + 1 for j in L[t]}; streak = ns
    bm = np.nanmean(np.where(U[t], OAf[t1 + 1] / OAf[t + 1] - 1, np.nan)); bm50 = np.nanmean(np.where(U[t], OAf[min(T - 1, t + 51)] / OAf[t + 1] - 1, np.nan))
    jj = np.nonzero(U[t] & np.isfinite(R4[t]))[0]; rp = pd.Series(R4[t, jj], index=jj).rank(pct=True)
    groups = [(j, '新進（第 1 期）' if ns[j] == 1 else ('續抱 第 2 期' if ns[j] == 2 else '續抱 第 3 期以上')) for j in L[t]] + [(j, '剛被剔除（上期在、本期不在）') for j in prev - L[t]]
    for j, g in groups:
        if not odd[j]: continue
        r = OAf[t1 + 1, j] / OAf[t + 1, j] - 1; r50 = OAf[min(T - 1, t + 51), j] / OAf[t + 1, j] - 1
        why = ''
        if g.startswith('剛被'):
            inr = rp.get(j, np.nan) > 0.9; why = '營收掉出前 10%' if not inr else ('離高點 >5%' if DH[t, j] < -0.05 else ('W%R ≥ 20' if WR[t, j] >= 20 else '其他（停牌／股池）'))
        rows.append(dict(t=d[t], g=g, x=r - bm, x50=r50 - bm50, r50=r50, gap=OA[t + 1, j] / CC[t, j] - 1, why=why, n=len(L[t])))
D = pd.DataFrame(rows); D['期'] = np.where(D.t.dt.year <= 2015, '2005–15', '2016–24')
def agg(X):
    return pd.Series({'筆數': len(X), '下一期超額': X.x.mean(), '下一期超額 中位': X.x.median(), '50 日超額': X.x50.mean(), '50 日左尾（≤−20%）': (X.r50 <= -0.2).mean(),
                      '50 日右尾（≥+30%）': (X.r50 >= 0.3).mean(), '隔日跳空': X.gap.mean()})
order = ['新進（第 1 期）', '續抱 第 2 期', '續抱 第 3 期以上', '剛被剔除（上期在、本期不在）']
out = ['# X1 主候選：新進 vs 續抱 vs 剛被剔除 的下一期表現（奇數、換股日 2005-01～2024-08；隔日開盤進出；超額＝減同期股池等權；未扣成本）\n']
for nm, X in (('全期', D), ('2005–15', D[D.期 == '2005–15']), ('2016–24', D[D.期 == '2016–24'])):
    out.append(f'\n## {nm}\n' + X.groupby('g').apply(agg).reindex(order).to_markdown(floatfmt='.4f'))
Dx = D[D.g.str.startswith('剛被')]
out.append('\n## 剛被剔除：依剔除原因\n' + Dx.groupby('why').apply(agg).to_markdown(floatfmt='.4f'))
sh = D.groupby(['t', 'g']).size().unstack(fill_value=0); tot = sh[[c for c in order[:3] if c in sh]].sum(axis=1)
out.append(f"\n每期名單中：新進占 {(sh.get('新進（第 1 期）', 0) / tot).mean():.0%}、續抱 2 期 {(sh.get('續抱 第 2 期', 0) / tot).mean():.0%}、3 期以上 {(sh.get('續抱 第 3 期以上', 0) / tot).mean():.0%}（奇數）")
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_X1續抱.md', 'w').write(txt)
