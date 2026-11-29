# 因子庫：每個因子只算一次，存成 T×N 快取（lab/cache/kit/），之後所有策略共用。
# 新因子：在 FACTORS 加一個「名稱 → 計算函數」，函數收 Base、回傳 T×N 陣列（或 T 長度的大盤序列）。
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('core', 'data', 'exp'): sys.path.insert(0, str(LAB / p))
CROOT = Path(os.environ.get('LAB_CACHE') or (LAB / 'cache')).resolve()
CACHE = CROOT / 'kit'


class Base:
    """面板與基本特徵（延遲載入）。"""
    def __init__(self):
        from panel import load as load_panel
        from feat import load_feat
        self.P = load_panel(); self.F = load_feat('AF')
        self.dates = self.P['dates']; self.T, self.N = self.P['C'].shape
        self.keys = self.P['meta']['security_key'].astype(str).to_numpy()
        self.sid = self.P['meta']['stock_id'].astype(str).to_numpy()
        info = json.loads((CROOT / 'panel' / 'info.json').read_text(encoding='utf-8'))
        self.stamp = f"{info.get('tag')}_{str(info.get('built')).replace(':', '').replace(' ', '_')}"
        self._mem = {}

    def get(self, name):
        if name in self._mem: return self._mem[name]
        f = CACHE / self.stamp / f'{name}.npy'
        if f.exists(): a = np.load(f, mmap_mode='r')
        else:
            if name not in FACTORS: raise KeyError(f'因子庫沒有「{name}」：先在 lab/kit/data.py 的 FACTORS 加上計算方式')
            if not f.parent.exists():                    # 面板重建後，舊面板的因子快取全部作廢
                import shutil
                for old in CACHE.glob('*'):
                    if old.is_dir() and old.name != self.stamp: shutil.rmtree(old, ignore_errors=True)
            a = FACTORS[name](self); f.parent.mkdir(parents=True, exist_ok=True); np.save(f, a)
            a = np.load(f, mmap_mode='r')
        self._mem[name] = a; return a


def _full(B, a, fill):
    a = np.asarray(a)
    if a.ndim == 2 and a.shape[1] != B.N:
        o = np.full((B.T, B.N), fill, a.dtype); o[:, B._cols] = a; return o
    return a


def _signals(B):
    if not hasattr(B, '_dbg'):
        import signals
        signals.build('fix', mode='fix', P=B.P, F=B.F)
        S = signals.compute('fix', P=B.P, F=B.F); B._dbg = S['_dbg']; B._cols = B._dbg['cols']; del S
    return B._dbg


def f_pool(B): return _full(B, _signals(B)['pool'], False).astype(bool)
def f_U(B): return _full(B, _signals(B)['U'], False).astype(bool)
def f_TLD(B): return _full(B, np.asarray(_signals(B)['Tr'], np.float64), np.nan).astype(np.float64)
def f_VALID(B): return np.asarray(B.F['VALID'], bool)
def f_CA(B): return np.asarray(B.F['CA'], np.float64)
def f_CAff(B): return pd.DataFrame(np.asarray(B.F['CA'], np.float64)).ffill().to_numpy()      # 停牌日沿用前收
def f_OA(B): return np.asarray(B.F['OA'], np.float64)
def f_ATR(B): return np.asarray(B.F['ATR'], np.float64)


def f_DH250(B):
    """收盤 ÷ 250 日最高 − 1（還原價、前值填補；M-232）。"""
    C = pd.DataFrame(np.asarray(B.F['CA'], np.float64)).ffill(); H = pd.DataFrame(np.asarray(B.F['HA'], np.float64)).ffill()
    return (C / H.rolling(250, min_periods=200).max() - 1).to_numpy()


def f_R6(B):
    """營收近 3 月 ÷ 近 12 月（可取得日：當月 10 日後用上月，M-180）。"""
    import M180
    from L123 import daily_from_monthly
    return daily_from_monthly(M180.r6_factors(B.dates)['R6 營收短長比'], B.dates, B.keys).astype(np.float64)


def f_B4(B):
    """集保散戶 1 個月變化（M-129；正值＝散戶增加）。"""
    from M127 import tdcc_factors
    from L123 import daily_from_monthly
    return daily_from_monthly(tdcc_factors(B.dates)["B4 散戶 1 月變化"], B.dates, B.keys).astype(np.float32).astype(np.float64)


def f_LASTV(B):
    V = np.asarray(B.F['VALID'], bool)
    return np.array([np.nonzero(V[:, j])[0].max() if V[:, j].any() else -1 for j in range(B.N)])


def f_TAIEX_P(B): return B.P['index']['TAIEX_P'].reindex(B.dates).ffill().to_numpy()
def f_TAIEX_TR_RET(B): return B.P['index']['TAIEX_TR'].reindex(B.dates).ffill().pct_change().fillna(0).to_numpy()


def f_BEAR_BULLLINE(B):
    """大盤多空點（上個月第一個交易日到當日收盤最高＋最低中點）之下＝True（L-155）。"""
    from L155 import bull_line
    return bull_line(f_TAIEX_P(B), B.dates)


FACTORS = {'pool': f_pool, 'U': f_U, 'TLD': f_TLD, 'VALID': f_VALID, 'CA': f_CA, 'CAff': f_CAff, 'OA': f_OA, 'ATR': f_ATR,
           'DH250': f_DH250, 'R6': f_R6, 'B4': f_B4, 'LASTV': f_LASTV, 'TAIEX_P': f_TAIEX_P, 'TAIEX_TR_RET': f_TAIEX_TR_RET,
           'BEAR_BULLLINE': f_BEAR_BULLLINE}
