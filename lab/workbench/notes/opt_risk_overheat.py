"""觀察（使用者：針對大盤過熱後的急跌、以及一起跌的情況）：選擇權隱含風險能不能事先示警
【執行前覆盤，寫於看結果之前】
重開理由（大盤擇時類已結案）：新資訊＝自算的 TXO 隱含波動率（M-412 時誤以為只有 2026-03 起的 VIX，改用已實現波動）；選擇權價格從未測過。
反駁先寫：M-286 過熱日 88% 之後 10 日沒有開始回撤；O-143 大跌機率的資訊在大盤自己的波動裡已有 → 選擇權必須勝過 20 日已實現波動（RV）才算新資訊。
資料：2004-01（組合自 2007-01）～2024-11-22，20 日結果不越過；大盤是單一序列，不能奇偶切分 → 兩期（–2015／2016–24）；X1＋SP 用全部代碼（已用過）。保留集不看。
訊號（t 日收盤後可知、t＋1 收盤起算結果；皆換成過去 250 日百分位，≥80 為「高」）：
  ①ATM（30 日價平 IV）②偏斜＝put1÷atm−1（下跌保護相對貴）③溢價＝atm−RV20 ④PCO 賣買權未平倉比 ⑤dIV5＝IV 5 日變化；對照 RV20。
過熱（主）＝加權指數距 250 日高 ≤3% 且 60 日報酬在過去 750 日前 30%；另版＝股池站上 50 日線比例在全期前 20%（M-286，含未來分位、只當對照）。
結果：A 急跌＝之後 20 日內加權指數最低收盤 ≤ −7%；B 一起跌＝X1 50＋SP 50 之後 20 日最低 ≤ −8% 且加權指數最低 ≤ −5%。另報 20 日平均報酬。
判準（事前固定，A、B 各自判；A 只看過熱日、B 看全部日）：訊號高 vs 其他 的機率比 ≥1.5、兩期皆 >1.2、60 日區塊抽樣 95% 下界 >1、且在 RV20 低／高兩半內方向都 >1。5 訊號 × 2 結果＝10 個檢定，未修正；單獨過一個要當可疑。
用法檢查（只對通過者解讀，但全部列出）：訊號高時組合隔日起減半，對照＝固定曝險到同平均曝險；比 Calmar。
事前預期：A 0～1 個過、B 0～1 個過；最可能是 dIV5 或 ATM，但與 RV 重疊。"""
import sys, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; CP = LAB / 'cache' / 'x1sp_daily.pkl'
if not CP.exists():
    s = open('mom_crash_x1sp_qt.py', encoding='utf-8').read(); exec(s.split('# 動能多空月報酬')[0]); D.to_pickle(CP)
G = pd.read_pickle(CP); sys.path[:0] = [str(LAB / p) for p in ('workbench', 'kit', 'core', 'exp', 'data')]
import wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init(); BR = np.asarray(wb.f('mkt_breadth', n=50).a, float)
d = wb._d(); dt = pd.DatetimeIndex(d.dates); END = pd.Timestamp('2024-11-22'); O = pd.read_pickle(LAB / 'cache' / 'opt_iv.pkl'); px = pd.Series(np.asarray(d.taiex, float), index=dt)[:END]; BR = pd.Series(BR, index=dt)[:END]
Z = pd.DataFrame(index=px.index).join(O); lr = np.log(px).diff(); Z['RV'] = lr.rolling(20).std() * 252 ** .5
S = pd.DataFrame({'ATM': Z.atm, '偏斜': Z.put1 / Z.atm - 1, '溢價': Z.atm - Z.RV, 'PCO': Z.pco, 'dIV5': Z.atm - Z.atm.shift(5), 'RV20': Z.RV}); PC = S.rolling(250, min_periods=200).rank(pct=True) * 100
f20 = lambda v: pd.concat([v.shift(-k) / v - 1 for k in range(1, 21)], axis=1); FM = f20(px); mn = FM.min(axis=1).where(FM.iloc[:, -1].notna()); r20 = FM.iloc[:, -1]
nv = (1 + G.組合).cumprod().reindex(px.index); FC = f20(nv); mc = FC.min(axis=1).where(FC.iloc[:, -1].notna()); rc = FC.iloc[:, -1]
hot = (px / px.rolling(250).max() >= .97) & ((px / px.shift(60) - 1).rolling(750, min_periods=500).rank(pct=True) >= .7); hot2 = BR >= BR[BR.index >= '2004'].quantile(.8); A = (mn <= -.07).where(mn.notna()); B = ((mc <= -.08) & (mn <= -.05)).where(mc.notna() & mn.notna()); y0 = px.index >= '2004-01-01'
rng = np.random.default_rng(1); nB = 2000
def ratio(sig, ev, base):
    k = base & sig.notna() & ev.notna() & y0; s, e = (sig[k] >= 80).to_numpy(), ev[k].astype(float).to_numpy(); ix = np.nonzero(k.to_numpy())[0]; yr = px.index[k].year.to_numpy(); q = lambda m: (e[m & s].mean() if (m & s).any() else np.nan, e[m & ~s].mean() if (m & ~s).any() else np.nan); al = np.ones(len(e), bool); p1, p0 = q(al)
    bl = ix // 60; u = np.unique(bl); T_ = np.array([[(e * s)[bl == b].sum(), s[bl == b].sum(), (e * ~s)[bl == b].sum(), (~s)[bl == b].sum()] for b in u]); W = T_[rng.integers(0, len(u), (nB, len(u)))].sum(1)
    with np.errstate(all='ignore'): b = (W[:, 0] / W[:, 1]) / (W[:, 2] / W[:, 3])
    b = b[np.isfinite(b)]; f = lambda m: (lambda z: z[0] / z[1] if z[1] and np.isfinite(z[1]) else np.nan)(q(m)); rv = PC.RV20[k].to_numpy(); return dict(天=len(e), 高天=int(s.sum()), 高=p1 * 100, 其他=p0 * 100, 倍=p1 / p0, 下=np.quantile(b, .025), 上=np.quantile(b, .975), 前=f(yr <= 2015), 後=f(yr > 2015), RV低半=f(rv < 50), RV高半=f(rv >= 50))
def ep(ev, base):    # 獨立事件段數（相隔 >20 日）
    t = np.nonzero((ev.fillna(False).astype(bool) & base & y0).to_numpy())[0]; return 0 if not len(t) else 1 + int((np.diff(t) > 20).sum())
al = pd.Series(True, index=px.index)
for nm, ev, base, rr in (('A 過熱後急跌（主定義）', A, hot, r20), ('A′ 過熱另版（廣度）', A, hot2, r20), ('A 全部日（對照）', A, al, r20), ('B 一起跌（全部日）', B, al, rc), ('B 一起跌（過熱日）', B, hot, rc)):
    k = base & ev.notna() & y0; print(f'\n## {nm}：{int(k.sum())} 天，事件率 {ev[k].astype(float).mean():.1%}，獨立事件約 {ep(ev, base)} 段'); T = pd.DataFrame({c: ratio(PC[c], ev, base) for c in PC}).T
    T['20日報酬 高|其他'] = [f'{rr[k & (PC[c] >= 80)].mean()*100:+.1f}|{rr[k & (PC[c] < 80)].mean()*100:+.1f}' for c in PC]; T['過'] = (T.倍 >= 1.5) & (T.前 > 1.2) & (T.後 > 1.2) & (T.下 > 1) & (T.RV低半 > 1) & (T.RV高半 > 1); print(T.map(lambda v: round(v, 2) if isinstance(v, float) else v).to_string())
print('\n訊號相關（百分位）\n', PC.corr().round(2).to_string())
# 急跌前：X1＋SP ≥10% 的回撤段起點、起點前一日各訊號百分位
n = nv.dropna(); w = n / n.cummax() - 1; st = []; i = 0; idx = n.index
while i < len(n):
    if w.iloc[i] > -1e-12: i += 1; continue
    a = i - 1; z = i
    while z < len(n) and w.iloc[z] < -1e-12: z += 1
    if w.iloc[i:z].min() <= -.10: e = i + int(np.argmin(w.iloc[i:z])); t5 = next(q for q in range(i, z) if w.iloc[q] <= -.05); st.append(dict(起=idx[a].date(), 組合=round(w.iloc[e] * 100, 1), 大盤=round((px[idx[e]] / px[idx[a]] - 1) * 100, 1), 過熱=bool(hot[idx[a]]), **{c: PC[c].get(idx[a]) for c in PC}, **{'跌5%時 ' + c: PC[c].get(idx[t5]) for c in ('ATM', '偏斜', 'dIV5')}))
    i = z
E = pd.DataFrame(st); print('\n回撤 ≥10% 起點當天的訊號百分位（≥80＝示警）\n', E.round(0).to_string()); print('示警段數', {c: int((E[c] >= 80).sum()) for c in PC}, '／', len(E))
# 用法
def pf(r): v = np.cumprod(1 + r); y = v[-1] ** (252 / len(r)) - 1; m = (v / np.maximum.accumulate(np.r_[1, v])[1:] - 1).min(); return y * 100, m * 100, y / -m
R_ = G.組合; P2 = PC.reindex(R_.index); print('\n減半用法（訊號高→次日收盤後起減半；換倉成本每次半倉單邊 0.45%）'); print('原', tuple(round(q, 2) for q in pf(R_.to_numpy())))
for c in PC:
    e = pd.Series(np.where(P2[c] >= 80, .5, 1.), index=R_.index).shift(2).fillna(1.); r = R_ * e - e.diff().abs().fillna(0) * .0045; f = e.mean(); seg = [(pf(r[m].to_numpy())[2], pf((R_ * f)[m].to_numpy())[2]) for m in (R_.index.year <= 2015, R_.index.year > 2015)]; print(f'{c} 平均曝險 {f:.0%} 換倉 {int((e.diff().abs()>0).sum())} 次', '訊號', tuple(round(q, 2) for q in pf(r.to_numpy())), '固定曝險', tuple(round(q, 2) for q in pf((R_ * f).to_numpy())), '兩期 Calmar 訊號|固定', [f'{a:.2f}|{b:.2f}' for a, b in seg])
