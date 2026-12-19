# 觀察（奇數）：X1 主候選換股日的進場價位比較——訊號日收盤／隔日開盤（現行）／隔日均價近似／隔日收盤；名單對最後一天價格的敏感度
import sys
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd
from data import Base
import engine, full
B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
odd = pd.Series(np.asarray(B.sid).astype(str)).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 1).to_numpy()
END = pd.Timestamp('2024-08-31')
V = np.asarray(B.F['VALID'], bool); CA = np.asarray(B.F['CA'], np.float64); Cff = np.asarray(B.get('CAff'), np.float64)
af = np.where(CA > 0, Cff / CA, np.nan)
from M469 import adj_ohlc
OA, HA, LA, CC, _tr, _atr, _v = adj_ohlc(B)
LU = np.asarray(B.get('LUL'), bool)
OAf = pd.DataFrame(OA).ffill().to_numpy()
xs = full.FullSim(engine.load_spec('x_dh5'), B); rd = [t for t in xs.rd if d[t] <= END]
R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64)
rows = []; stab = []
for a, t in enumerate(rd[:-1]):
    t1 = rd[a + 1]; xl = np.asarray(xs.lists(t)); prev = set(xs.lists(rd[a - 1])) if a > 0 else set()
    # 名單敏感度：營收條件不變，價格條件改用前一日收盤
    jj = np.nonzero(xs.U[t] & np.isfinite(R4[t]))[0]
    if len(jj) >= 50 and len(xl):
        rp = pd.Series(R4[t, jj], index=jj).rank(pct=True); P = rp.index[rp > 0.9].to_numpy()
        alt = set(P[(WR[t - 1, P] < 20) & (DH[t - 1, P] >= -0.05)]); s = set(xl)
        stab.append((d[t], len(s), len(s & alt) / len(s), len(alt - s)))
    ex = OAf[t1 + 1]                                         # 共同出場：下次換股日隔日開盤（現行）
    for j in xl:
        if not odd[j]: continue
        p = dict(c0=CC[t, j], o1=OA[t + 1, j], vw1=np.nanmean([OA[t + 1, j], HA[t + 1, j], LA[t + 1, j], CC[t + 1, j]]), c1=CC[t + 1, j])
        r = {k: ex[j] / v - 1 if np.isfinite(v) and v > 0 else np.nan for k, v in p.items()}
        rows.append(dict(t=d[t], j=j, new=j not in prev, lu1=bool(LU[t + 1, j]), gap=p['o1'] / p['c0'] - 1, d1=p['c1'] / p['c0'] - 1, **{f'r_{k}': v for k, v in r.items()}))
D = pd.DataFrame(rows); D['期'] = np.where(D.t.dt.year <= 2015, '2005–15', '2016–24')
S = pd.DataFrame(stab, columns=['t', 'n', 'keep', 'add'])
def agg(X):
    return pd.Series({'筆數': len(X), '訊號日收盤進': X.r_c0.mean(), '隔日開盤進（現行）': X.r_o1.mean(), '隔日均價近似 (O+H+L+C)/4': X.r_vw1.mean(), '隔日收盤進': X.r_c1.mean(),
                      '收盤進 − 開盤進': (X.r_c0 - X.r_o1).mean(), '隔日跳空 平均': X.gap.mean(), '隔日跳空 中位': X.gap.median(), '隔日全天漲跌': X.d1.mean(),
                      '隔日開盤漲停（買不到）': X.lu1.mean()})
out = ['# X1 主候選：換股日進場價位比較（奇數、2005-01～2024-08；共同出場＝下次換股日隔日開盤；未扣成本）\n']
for nm, X in (('全部名單股', D), ('只算新進（上月不在名單、須實際買進）', D[D.new])):
    tb = X.groupby('期').apply(agg).T; tb['全期'] = agg(X); out.append(f'\n## {nm}\n' + tb.to_markdown(floatfmt='.4f'))
Dn = D[D.new]
yr = Dn.groupby(Dn.t.dt.year).apply(lambda X: pd.Series({'筆數': len(X), '跳空平均': X.gap.mean(), '收盤進−開盤進': (X.r_c0 - X.r_o1).mean()}))
out.append('\n## 新進股：逐年\n' + yr.to_markdown(floatfmt='.4f'))
# 跳空依名單特徵
Dn = Dn.assign(dh=DH[[d.get_loc(x) for x in Dn.t], Dn.j.values])
Dn['距高'] = pd.cut(Dn.dh, [-1, -0.03, -0.01, 1e-9, 1], labels=['−5%～−3%', '−3%～−1%', '−1%～0', '創新高'])
out.append('\n## 新進股：依換股日距 250 日高\n' + Dn.groupby('距高', observed=True).agg(筆數=('gap', 'size'), 跳空=('gap', 'mean'), 收盤進減開盤進=('r_c0', 'mean')).to_markdown(floatfmt='.4f'))
out.append(f"\n## 名單對最後一天價格的敏感度（全部代碼）\n- 名單平均 {S.n.mean():.1f} 檔；改用前一日收盤判斷距高、W%R 時，原名單仍入選 {S.keep.mean():.0%}，另多出 {S['add'].mean():.1f} 檔\n- 年化粗估（新進股每月跳空 × 12 × 新進比例）：{Dn.gap.mean() * 12 * D.new.mean():+.1%}／年（未計權重與現金）")
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_X1進場價位.md', 'w').write(txt)
