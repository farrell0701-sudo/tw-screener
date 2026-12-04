# M-400：大型股恐慌超跌的流動性提供——觸發事件、E0 立即／B1 個股落底／B2 大盤落底（探索：奇數代碼 2005–15）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full

FEE, TAX, SLIP = 0.00085, 0.003, 0.0015; NB = 2000


def rev_yoy(B):
    import M120
    W = M120.rev_factors()['R1 單月年增'].copy(); W.columns = W.columns.astype(str)
    per = B.dates.to_period('M'); m = np.where(B.dates.day > 10, per - 1, per - 2)
    return W.reindex(index=pd.PeriodIndex(m, freq='M')).reindex(columns=pd.Index(np.asarray(B.keys).astype(str))).to_numpy(np.float64)


def main(parity=1, lo='2005-01-01', hi='2015-12-31', confirm=False):
    B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); sid = np.asarray(B.sid).astype(str)
    half = np.array([s[-1].isdigit() and int(s[-1]) % 2 == parity for s in sid])
    fs = full.FullSim(engine.load_spec('x_dh5'), B)
    U, V, OA, LU, LD, OS = fs.U, fs.V, fs.OA, fs.LU, fs.LD, fs.OS
    CA = np.asarray(B.get('CAff'), np.float64); HA = np.asarray(B.F['HA'], np.float64)
    AMT = np.asarray(B.P['AMT'], np.float64); AMT = np.where(V, AMT, np.nan)
    tp = pd.Series(np.asarray(B.get('TAIEX_P'), np.float64), index=d)
    yoy = rev_yoy(B)
    a60 = pd.DataFrame(AMT).rolling(60, min_periods=40).mean().to_numpy()
    a20p = pd.DataFrame(AMT).rolling(20, min_periods=15).mean().shift(5).to_numpy()
    mx5 = pd.DataFrame(AMT).rolling(5, min_periods=3).max().to_numpy()
    r5 = np.full(CA.shape, np.nan)
    with np.errstate(all='ignore'): r5[5:] = CA[5:] / CA[:-5] - 1
    m5 = (tp / tp.shift(5) - 1).to_numpy()
    ma10 = pd.DataFrame(CA).rolling(10).mean().to_numpy(); tma5 = tp.rolling(5).mean().to_numpy()
    I0, I1 = int(d.searchsorted(pd.Timestamp(lo))), int(d.searchsorted(pd.Timestamp(hi), side='right'))
    L100 = np.zeros(CA.shape, bool)
    for t in range(I0 - 1, min(I1 + 15, T)):
        v = np.where(U[t], a60[t], -np.inf); k = np.argpartition(-v, 100)[:100]; k = k[np.isfinite(v[k])]; L100[t, k] = True
    def trade(j, e):
        for _ in range(3):                       # 漲停鎖死等買不到：最多順延 3 日
            if e >= T - 1: return None
            if V[e, j] and OA[e, j] > 0 and not LU[e, j] and not OS[e, j]: break
            e += 1
        else: return None
        en = OA[e, j]; k = e; mae = 0.0
        while k < T - 1:
            r = CA[k, j] / en - 1; mae = min(mae, r)
            if (np.isfinite(ma10[k, j]) and CA[k, j] >= ma10[k, j]) or r >= 0.08 or (k - e + 1) >= 10 or r <= -0.15: break
            k += 1
        x = k + 1
        while x < T - 1 and (LD[x, j] or not (OA[x, j] > 0 or OS[x, j])): x += 1
        ex = OA[x, j] if OA[x, j] > 0 else CA[x, j]
        return ex * (1 - FEE - TAX - SLIP) / (en * (1 + FEE + SLIP)) - 1, x - e, mae
    ev = []; last = {}
    for t in range(max(I0, 30), I1):
        c = L100[t] & half & (r5[t] <= -0.10) & (r5[t] - m5[t] <= -0.06) & (mx5[t] >= 2 * a20p[t]) & (yoy[t] > 0)
        for j in np.nonzero(c)[0]:
            if t - last.get(j, -99) < 20: continue
            last[j] = t; ev.append((t, j))
    mon = (tp.resample('ME').last().pct_change()).to_dict(); crash = lambda t: mon.get(d[t].to_period('M').to_timestamp('M'), 0) <= -0.08
    res = {}; rows_all = {}
    for mode in ('E0', 'B1', 'B2'):
        rows = []
        for (t, j) in ev:
            if mode == 'E0': e = t + 1
            elif mode == 'B1':
                e = next((q + 1 for q in range(t + 1, min(t + 6, T - 1)) if CA[q, j] > HA[q - 1, j]), None)
            else:
                e = next((q + 1 for q in range(t + 1, min(t + 6, T - 1)) if tp.iloc[q] > tma5[q]), None)
            if e is None: continue
            tr = trade(j, e)
            if tr is None: continue
            rows.append((d[t].to_period('M'), tr[0], tr[1], tr[2], crash(t), t))
        df = pd.DataFrame(rows, columns=['m', 'r', 'days', 'mae', 'crash', 't']); rows_all[mode] = df
        mm = df.groupby('m').r.agg(['sum', 'count']); rng = np.random.default_rng(0); bs = []
        for _ in range(NB):
            s = rng.integers(0, len(mm), len(mm)); bs.append(mm['sum'].to_numpy()[s].sum() / mm['count'].to_numpy()[s].sum())
        res[mode] = dict(事件=len(df), 月數=len(mm), 平均=df.r.mean(), P=(np.array(bs) > 0).mean(), 左尾=(df.r <= -0.10).mean(), 右尾=(df.r >= 0.10).mean(),
                         天數=df.days.mean(), MAE=df.mae.mean(), 崩盤月=df.r[df.crash].mean() if df.crash.any() else np.nan, 崩盤月數=int(df.crash.sum()), 其他=df.r[~df.crash].mean())
    # 隨機對照：E0 觸發日，同日 L100 同半邊成員全部進場、同出場規則
    base = []
    for t in sorted(set(t for t, _ in ev)):
        rr = [trade(j, t + 1) for j in np.nonzero(L100[t] & half)[0]]; rr = [x[0] for x in rr if x]
        if rr: base.append(np.mean(rr))
    bmean = float(np.mean(base)) if base else np.nan
    e0 = res['E0']
    nomE0 = e0['平均'] >= 0.01 and e0['P'] >= 0.8 and e0['事件'] >= 100 and e0['左尾'] <= 0.15 and e0['平均'] - bmean >= 0.01
    def nomB(b): return b['事件'] >= 60 and (b['平均'] >= e0['平均'] or (b['左尾'] <= e0['左尾'] - 0.03 and b['平均'] >= e0['平均'] - 0.005))
    if confirm:
        okE0 = e0['平均'] >= 0.005 and e0['P'] >= 0.7 and e0['左尾'] <= 0.15 and e0['平均'] - bmean >= 0.005
        verdict = {'E0': '確認通過' if okE0 else '確認失敗'}
    else:
        verdict = {'E0': '提名' if nomE0 else '不提名', 'B1': '提名' if nomB(res['B1']) else '不提名', 'B2': '提名' if nomB(res['B2']) else '不提名'}
    f = lambda x: f'{x:+.2%}'
    L = [f"# M-400{'B' if confirm else ''}：大型股恐慌超跌流動性提供（{'偶數' if parity == 0 else '奇數'}代碼 {lo[:4]}–{hi[:4]}）\n",
         '每筆淨報酬（含來回 0.77% 成本）；出場：收盤 ≥ 10 日均線／+8%／滿 10 日／−15%，次日開盤賣。\n',
         '| 進場 | 事件 | 月數 | 平均淨報酬 | P(>0) | 左尾（≤−10%） | 右尾（≥+10%） | 平均天數 | 平均 MAE | 崩盤月平均（筆數） | 其他月平均 | 判定 |', '|' + '---|' * 12]
    for mo, r in res.items():
        L.append(f"| {mo} | {r['事件']} | {r['月數']} | {f(r['平均'])} | {r['P']:.2f} | {r['左尾']:.1%} | {r['右尾']:.1%} | {r['天數']:.1f} | {r['MAE']:.1%} | {f(r['崩盤月'])}（{r['崩盤月數']}） | {f(r['其他'])} | {verdict.get(mo, '—')} |")
    L.append(f"\n- 同日隨機對照（L100 同半邊成員全部、同出場規則）平均：{f(bmean)}；E0 − 對照：{f(e0['平均'] - bmean)}。")
    yr = rows_all['E0'].assign(y=lambda x: [d[t].year for t in x.t]).groupby('y').r.agg(['count', 'mean'])
    L.append('- E0 逐年（筆數／平均）：' + '；'.join(f'{y} {int(c)}／{m:+.1%}' for y, (c, m) in yr.iterrows()))
    head = '；'.join(f'{k} {v}' for k, v in verdict.items()) + f"（E0 平均 {f(e0['平均'])}、P {e0['P']:.2f}、事件 {e0['事件']}）"
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
