# 觀察 O-183：有了定版（T2 60%＋T1 40%）之後，SP 對 X1 還有沒有加分（使用者 2026-12-28 指定組合）
# 組合（每月第一個交易日拉回目標比例、計移轉成本；比例事前固定，不找最佳）：
#   甲 X1 50＋SP 50；乙 X1 50＋定版 50（對照）；丙 X1、SP、定版 各 1/3；丁 X1 50＋定版 25＋SP 25（使用者指定）。另列 X1、SP、定版單獨、大盤
# 事前標準（使用者 L-311 的搭配標準）：「SP 有加分」＝丙或丁 − 乙 的 Calmar，2016–20 與 2021–24 合計 >0，且任一段 > −0.05；三組種子各自報方向；|差| <0.15 視為無差別（M-260）
# 口徑：SP 規則＝L-311B；全部代碼；滑價統一每邊 0.30%（定版原設 0.15%，另列原設）；3 組種子 × 100 路徑、同編號配對、取中位；2007-01～2024-11-22（SP 保留集不看，定版也只看到同一天）
# 已知：四個策略這段資料都看過 → 樣本內；定版的規則也在這段調過，偏樂觀；O-093 已看過乙 2.44／2.73（原滑價、2005 起）
import sys, pickle
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(LAB / p) for p in ('exp', 'kit', 'core', 'data')]; import L311 as Q, L311B as R, engine, full; from rank import RankSim
CD = LAB / 'cache' / 'o183'; END = pd.Timestamp(Q.END); LX, AM, d, X0, dt = R.lists('A'); B = X0.B; i0 = int(dt.searchsorted(pd.Timestamp(Q.START))); T = int(dt.searchsorted(END, side='right')); ds = dt[i0:T]
s = Q.SP(engine.load_spec('x_dh5'), B); s.LX = LX; s.rd = sorted(LX); s.RD = set(s.rd); s.parity = np.asarray(d.parity); Q.SIM.update(SP=s, X1=full.FullSim(engine.load_spec('x_dh5'), B)); RS = {k: RankSim(engine.load_spec(f), B) for k, f in (('T1', 'v41'), ('T2', 'x1'))}
def job(a):
    k, sb, p, sl = a; fp = CD / f'{k}_{sb}_{p}_{int(sl * 1e4)}.pkl'
    if fp.exists(): return a, pickle.loads(fp.read_bytes())
    if k in RS: RS[k].SLIP = sl; r, tr, ex = RS[k].path(p, end=T, seed_base=sb); o = (r.reindex(ds).fillna(0).to_numpy(), float(ex.reindex(ds).mean()), [(t[0], t[1], t[3]) for t in tr if t[1] >= ds[0]] if p < 10 else None)
    else: q = Q.one((k, None, sb, p, sl)); o = (q[0], float(q[2][:, 1].mean()), None)
    fp.write_bytes(pickle.dumps(o)); return a, o
JOBS = [(k, sb, p, .003) for sb in (1000, 2000, 3000) for p in range(100) for k in ('T1', 'T2', 'SP', 'X1')] + [(k, 1000, p, .0015) for p in range(100) for k in ('T1', 'T2')]
if __name__ == '__main__':
    with Pool(2) as po:
        for n, _ in enumerate(po.imap_unordered(job, JOBS, chunksize=4)):
            if n % 100 == 0: print(n, '／', len(JOBS), flush=True)
    print('完成', flush=True)
