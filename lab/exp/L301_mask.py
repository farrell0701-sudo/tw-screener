# L-301 用：階梯（M-476 固定切點）與「回測後再創高 A」每日旗標（全部代碼，只用當日以前資訊）
import sys, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'workbench')]
import wb
STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}


def flags():
    cp = LAB / 'cache/L301_flags.npz'
    wb.plt = None
    with contextlib.redirect_stdout(io.StringIO()): wb.init()
    d = wb._d()
    if cp.exists():
        z = np.load(cp); return z['stair'], z['A'], z['C'], z['C90'], list(d.keys)
    C = d.C
    e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
    cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
    AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
    SI = np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26])
    stair = np.zeros(C.shape, bool)
    for s, a in STAIR: stair |= (SI == s) & (AI == a)
    stair &= np.isfinite(SP) & np.isfinite(AP)
    hi60 = pd.DataFrame(C).rolling(60, min_periods=55).max().to_numpy()
    SPd = pd.DataFrame(SP); spmax = SPd.rolling(60, min_periods=55).max().to_numpy()
    ago = SPd.rolling(60, min_periods=55).apply(lambda x: 59 - np.nanargmax(x), raw=True).to_numpy()
    nh = (C >= hi60 - 1e-9) & (SP >= 5) & np.isfinite(spmax)
    with np.errstate(all='ignore'): ratio = SP / spmax
    A = nh & (ratio >= .6) & (ratio < .95) & (ago >= 10); Cc = nh & (ratio >= .95); C90 = nh & (ratio >= .90)
    np.savez_compressed(cp, stair=stair, A=A, C=Cc, C90=C90); return stair, A, Cc, C90, list(d.keys)


def recent(F, k):
    """過去 k 個交易日內（含當日）出現過 F"""
    if k <= 0: return F.copy()
    return pd.DataFrame(F.astype(np.int8)).rolling(k + 1, min_periods=1).max().to_numpy().astype(bool)
