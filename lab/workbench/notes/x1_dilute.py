# 觀察（奇數）：X1 主候選名單中的「稀釋股」（在名單、但不在兩因子前 10）是什麼背景；與價差×波動座標的關係
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import engine, full
import wb
from L301_mask import flags
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
dd = wb._d(); B = Base(); d = pd.DatetimeIndex(B.dates); assert list(B.keys) == list(dd.keys)
odd = dd.parity == 1; ind = np.asarray(dd.industry, dtype=object)
stair, A_, C95, C90, _ = flags()
C = dd.C
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
QT = ((SP >= 10) & (AP < 2.5)) | ((SP >= 30) & (SP < 50) & (AP >= 2.5) & (AP < 4.26))
SI = np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26])
F21 = wb._fwd(21); F50 = wb._fwd(50)
U = np.asarray(B.get('U'), bool) if 'U' in B.F else None
R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64)
MC = np.asarray(wb._shares()[0], np.float64) * C
xs = full.FullSim(engine.load_spec('x_dh5'), B); Uu = xs.U
tx = pd.Series(dd.taiex_tr, index=d); bull = (tx > tx.rolling(200).mean()).shift(1).to_numpy()
rows = []
for t in xs.rd:
    if d[t] < pd.Timestamp('2005-01-01') or d[t] > pd.Timestamp('2024-08-31'): continue
    xl = np.asarray(xs.lists(t))
    if not len(xl): continue
    jj = np.nonzero(Uu[t])[0]; f = pd.DataFrame({'a': R4[t, jj], 'b': DH[t, jj]}, index=jj).dropna()
    rk = f.rank(pct=True); comp = rk.mean(axis=1); top10 = set(comp.sort_values(ascending=False).index[:10])
    inl = comp.reindex(xl); rkin = inl.rank(ascending=False, method='first')   # 名單內名次（1＝最強）
    mcp = pd.Series(MC[t, jj], index=jj).rank(pct=True)
    for j in xl:
        if not odd[j]: continue
        rows.append(dict(date=d[t], j=j, n=len(xl), core=j in top10, rk=rkin.get(j, np.nan), r4p=rk.a.get(j, np.nan), dhp=rk.b.get(j, np.nan),
                         sp=SP[t, j], atr=AP[t, j], si=SI[t, j], ai=AI[t, j], stair=stair[t, j], qt=QT[t, j], mcp=mcp.get(j, np.nan), ind=ind[j],
                         bull=bool(bull[t]), f21=F21[t, j], f50=F50[t, j]))
D = pd.DataFrame(rows)
bm21 = {t: np.nanmean(np.where(Uu[t], F21[t], np.nan)) for t in xs.rd if 0 <= t < len(d)}
bm50 = {t: np.nanmean(np.where(Uu[t], F50[t], np.nan)) for t in xs.rd if 0 <= t < len(d)}
ti = {dt: i for i, dt in enumerate(d)}
D['x21'] = D.f21 - D.date.map(lambda x: bm21[ti[x]]); D['x50'] = D.f50 - D.date.map(lambda x: bm50[ti[x]])
D['g'] = np.where(D.core, '核心（兩因子前 10）', '稀釋'); D['big'] = D.n > 10
D['ys'] = np.where(D.date.dt.year <= 2015, '2005–15', '2016–24')
def agg(g): return pd.Series({'筆數': len(g), '21日超額': g.x21.mean(), '50日超額': g.x50.mean(), '50日左尾': (g.f50 <= -.2).mean(), '50日右尾': (g.f50 >= .3).mean(),
                              '營收百分位': g.r4p.median(), '距高百分位': g.dhp.median(), '價差%': g.sp.median(), 'ATR%': g.atr.median(), '市值百分位': g.mcp.median(),
                              '階梯內': g.stair.mean(), 'QT內': g.qt.mean()})
out = ['# X1 主候選名單：核心 vs 稀釋股（奇數、2005-01～2024-08 換股日、名單無略過；超額＝減同日股池等權；隔日開盤進出）\n']
out.append('## 全部（名單 > 10 檔與 ≤ 10 檔）\n' + D.groupby(['big', 'g']).apply(agg).to_markdown(floatfmt='.3f'))
Db = D[D.big]
out.append('\n## 名單 > 10 檔的月份：依期間\n' + Db.groupby(['ys', 'g']).apply(agg).to_markdown(floatfmt='.3f'))
out.append('\n## 名單 > 10 檔：依大盤 200 日線\n' + Db.groupby(['bull', 'g']).apply(agg).to_markdown(floatfmt='.3f'))
# 名單內名次五分位（只看 > 10 檔）
Db = Db.assign(rq=Db.groupby('date').rk.transform(lambda x: pd.qcut(x.rank(method='first'), 5, labels=['1 最強', '2', '3', '4', '5 最弱']) if len(x) >= 5 else np.nan))
out.append('\n## 名單 > 10 檔：名單內名次五分位（兩因子綜合排名）\n' + Db.groupby('rq', observed=True).apply(agg).to_markdown(floatfmt='.3f'))
# 座標：稀釋股 階梯／QT 內外
Db = Db.assign(階梯=Db.stair, QT=Db.qt)
for nm, col in (('階梯', '階梯'), ('QT', 'QT')):
    out.append(f'\n## 名單 > 10 檔：{nm}內外 × 核心／稀釋\n' + Db.groupby([col, 'g']).apply(agg).to_markdown(floatfmt='.3f'))
# 二維格：稀釋股的 50 日超額
pv = Db[~Db.core].pivot_table(index='si', columns='ai', values='x50', aggfunc='mean'); pn = Db[~Db.core].pivot_table(index='si', columns='ai', values='x50', aggfunc='size')
lab_s = ['<−10', '−10~0', '0~5', '5~10', '10~20', '20~30', '30~50', '≥50']; lab_a = ['<1.8', '1.8~2.5', '2.5~3.24', '3.24~4.26', '≥4.26']
pv.index = [lab_s[i] for i in pv.index]; pv.columns = [lab_a[i] for i in pv.columns]; pn.index = pv.index; pn.columns = pv.columns
out.append('\n## 稀釋股二維格：50 日超額（列＝價差%，欄＝ATR%）\n' + pv.to_markdown(floatfmt='+.3f') + '\n\n筆數\n' + pn.to_markdown(floatfmt='.0f'))
pv2 = Db[Db.core].pivot_table(index='si', columns='ai', values='x50', aggfunc='mean'); pv2.index = [lab_s[i] for i in pv2.index]; pv2.columns = [lab_a[i] for i in pv2.columns]
out.append('\n## 核心股二維格：50 日超額\n' + pv2.to_markdown(floatfmt='+.3f'))
txt = '\n'.join(out); print(txt); open('/home/claude/tw-screener/lab/workbench/notes/out_regime/結果_X1稀釋股.md', 'w').write(txt); D.to_pickle(LAB / 'cache/x1_dilute.pkl')
