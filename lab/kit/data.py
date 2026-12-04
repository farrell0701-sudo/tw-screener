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
        S = signals.compute('fix', P=B.P, F=B.F); B._dbg = S['_dbg']; B._cols = B._dbg['cols']
        # fix 快取只在過期時重寫（比面板舊、或規則不同）：同一程序可能已映射這些檔，Windows 不能覆寫映射中的檔（2026-11-29）
        inf = signals.OUT / 'fix' / 'info.json'; pin = LAB / 'cache' / 'panel' / 'info.json'
        fresh = False
        if inf.exists() and pin.exists() and inf.stat().st_mtime >= pin.stat().st_mtime:
            old = json.loads(inf.read_text(encoding='utf-8')).get('rules')
            fresh = json.dumps(old, sort_keys=True, default=str) == json.dumps(S['rules'], sort_keys=True, default=str)
        if not fresh: signals.save('fix', S)
        del S
    return B._dbg


def _sig(B):
    """修正模式訊號快取（RKX、RKV、ATRP、每日大盤狀態）；與 lab/core/sim.py make_ctx('fix') 用同一份。"""
    if not hasattr(B, '_S'):
        import signals
        _signals(B); B._S = signals.load_sig('fix')
    return B._S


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


def sig_for(B, rules=None, force=False):
    """依設定檔 signals.rules 取得修正模式訊號（RKX、RKV、ATRP、daily）。
    規則＝預設且 force＝False → 沿用 _sig（fix 快取）；否則以「面板戳記＋規則雜湊」命名建快取（lab/cache/sig/kit_*）。"""
    import hashlib, signals
    rules = dict(rules or {}); bad = set(rules) - set(signals.RULES)
    if bad: raise ValueError(f'signals.rules 有 signals.py 不認得的開關：{sorted(bad)}')
    full = {**signals.RULES, **rules}
    if full == signals.RULES and not force: return _sig(B)
    h = hashlib.sha1(json.dumps(full, sort_keys=True, default=str).encode()).hexdigest()[:10]
    name = f'kit_{B.stamp}_{h}'
    if not hasattr(B, '_sigs'): B._sigs = {}
    if force and name in B._sigs:                                # 先放掉舊映射（Windows 不能覆寫映射中的檔）
        import gc; B._sigs.pop(name); gc.collect()
    if force or name not in B._sigs:                             # force：每次都重建（M-261 換產業標籤時用）
        if not (signals.OUT / name / 'info.json').exists() or force:
            for old in signals.OUT.glob('kit_*'):                 # 面板重建後，舊面板的訊號快取作廢
                if old.is_dir() and not old.name.startswith(f'kit_{B.stamp}_'):
                    import shutil; shutil.rmtree(old, ignore_errors=True)
            signals.build(name, mode='fix', P=B.P, F=B.F, **rules)
        B._sigs[name] = signals.load_sig(name)
    return B._sigs[name]


# ---- 每日排名補空位型策略（X1、V4.1；lab/kit/rank.py）用：型別與 lab/core/sim.py make_ctx 完全相同（float32），才能逐筆重現
def f_CA32(B): return np.asarray(B.F['CA'], np.float32)
def f_OA32(B): return np.asarray(B.F['OA'], np.float32)
def f_CAff32(B): return pd.DataFrame(np.asarray(B.F['CA'], np.float32)).ffill().values
def f_RKX(B): return np.asarray(_sig(B)['RKX'], np.float32)          # X1 每日排名（1＝最好；空值＝非候選）
def f_RKV(B): return np.asarray(_sig(B)['RKV'], np.float32)          # V4.1 每日排名
def f_ATRP(B): return np.asarray(_sig(B)['ATRP'], np.float32)        # ATR ÷ 收盤
def _daily(B, k): return _sig(B)['daily'][k].reindex(B.dates).to_numpy(bool)
def f_BELOW200(B):
    """加權指數 < 200 日均線（當日收盤；sim 在 t 日收盤決定 t+1 買，所以等同「前一日」狀態，L-052）。併入 xgate（L-117，預設全 False）。"""
    return _daily(B, 'below') | _daily(B, 'xgate')
def f_BEAR_MODE(B): return _daily(B, 'bear_mode')                  # V4.1 空頭模式（200MA 下且非廣度爆發後 20 日）
def f_IAKF_OFF(B): return _daily(B, 'off')                         # IAKF 向下異常（5 日內）
def f_LDL(B): return np.asarray(B.P['LDL'], bool)                  # 跌停鎖死（tw-data 旗標）
def f_LUL(B): return np.asarray(B.P['LUL'], bool)                  # 漲停鎖死
def f_OSUS(B): return np.asarray(B.P['OSUS'], bool)                # 開盤價可疑
def f_LAST(B):
    """最後有效日（之後不再於上市櫃交易；資料最後一日仍有效者＝−1）。同 make_ctx 修正模式。"""
    V = np.asarray(B.F['VALID']); T_ = V.shape[0]; last = T_ - 1 - V[::-1].argmax(0); has = V.any(0)
    return np.where(has & (last < T_ - 1), last, -1)
def f_REL(B):
    """下市日列號（資料外＝T，永不回收）；下市 B 版本的資金回收日。"""
    dl = pd.to_datetime(B.P['meta']['delist_date']); d = B.dates; T_ = len(d)
    rel = np.where(dl.notna(), d.searchsorted(dl.fillna(d[-1]).values), T_)
    return np.where(rel >= T_, T_, rel)
def f_STALE20(B): return pd.DataFrame(np.asarray(B.F['VALID'])).rolling(20, min_periods=20).sum().values == 0



def f_R4M(B):
    """營收創高 R4（M-120）：第 t 日，日期 > 10 用上個月，否則上上個月（float64，供 X 線 monthly_full）。"""
    import M120
    W = M120.rev_factors()['R4 營收創高'].copy(); W.columns = W.columns.astype(str)
    per = B.dates.to_period('M'); m = np.where(B.dates.day > 10, per - 1, per - 2)
    return W.reindex(index=pd.PeriodIndex(m, freq='M')).reindex(columns=pd.Index(np.asarray(B.keys).astype(str))).to_numpy(np.float64)


def f_WR50(B):
    """Williams %R（個股自身最近 50 根有效 K 棒，還原高低收；0＝在 50 日高點）。同 L-165 wr50。"""
    V = np.asarray(B.F['VALID'], bool); H, L, C = (np.asarray(B.F[k], np.float64) for k in ('HA', 'LA', 'CA'))
    W = np.full(C.shape, np.nan)
    for j in range(C.shape[1]):
        ix = np.nonzero(V[:, j] & np.isfinite(C[:, j]))[0]
        if len(ix) < 50: continue
        hh = pd.Series(H[ix, j]).rolling(50).max().values; ll = pd.Series(L[ix, j]).rolling(50).min().values; c = C[ix, j]
        with np.errstate(all='ignore'): W[ix, j] = np.where(hh > ll, 100 * (hh - c) / (hh - ll), np.nan)
    return W


def f_DHC250(B):
    """收盤 ÷ 最近 250 個交易日（含當日）有效收盤最高 − 1（還原；無效日忽略；L-184 定義）。"""
    C = np.where(np.asarray(B.F['VALID'], bool), np.asarray(B.F['CA'], np.float64), np.nan)
    with np.errstate(all='ignore'): return C / pd.DataFrame(C).rolling(250, min_periods=1).max().to_numpy() - 1

FACTORS = {'CA32': f_CA32, 'OA32': f_OA32, 'CAff32': f_CAff32, 'RKX': f_RKX, 'RKV': f_RKV, 'ATRP': f_ATRP,
           'BELOW200': f_BELOW200, 'BEAR_MODE': f_BEAR_MODE, 'IAKF_OFF': f_IAKF_OFF, 'LDL': f_LDL, 'LUL': f_LUL, 'OSUS': f_OSUS,
           'LAST': f_LAST, 'REL': f_REL, 'STALE20': f_STALE20}
FACTORS |= {'pool': f_pool, 'U': f_U, 'TLD': f_TLD, 'VALID': f_VALID, 'CA': f_CA, 'CAff': f_CAff, 'OA': f_OA, 'ATR': f_ATR,
           'DH250': f_DH250, 'R6': f_R6, 'B4': f_B4, 'LASTV': f_LASTV, 'TAIEX_P': f_TAIEX_P, 'TAIEX_TR_RET': f_TAIEX_TR_RET,
           'BEAR_BULLLINE': f_BEAR_BULLLINE}
FACTORS |= {'R4M': f_R4M, 'WR50': f_WR50, 'DHC250': f_DHC250}
