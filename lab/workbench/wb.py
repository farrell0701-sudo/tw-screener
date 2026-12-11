# 研發工作台（Jupyter 用）：因子庫（參數可調）＋分位數報酬曲線＋條件事件（出場可調）＋自動紀錄。
# 用法見 lab/workbench/README.md 與「研發工作台.ipynb」。
# 口徑（與研究規則一致）：訊號用 t 日收盤後可得資料 → t+1 日開盤進場；隔日漲停鎖死者剔除；價格用還原價；興櫃日不算。
# 每次分析都自動存到 lab/workbench/runs/（不上傳 GitHub），並記下用到的期間；用到 2024-11-25 以後會標「保留集」。
import os, sys, json, time, datetime, subprocess
from pathlib import Path
import numpy as np, pandas as pd

WB = Path(__file__).resolve().parent; LAB = WB.parent; ROOT = LAB.parent
for p in ('data', 'core', 'exp', 'kit'): sys.path.insert(0, str(LAB / p))
RUNS = Path(os.environ.get('WB_RUNS') or (WB / 'runs')); RUNS.mkdir(parents=True, exist_ok=True)
CACHE = Path(os.environ.get('LAB_CACHE') or (LAB / 'cache')).resolve() / 'wb'
HOLDOUT = pd.Timestamp('2024-11-25')          # 新方向保留集起點（CLAUDE.md 第 3 節）
FORWARD = pd.Timestamp('2026-11-14')          # 前瞻保留集起點
COST = 0.0077                                 # 股票來回成本（手續費每邊 0.085%、證交稅 0.3%、滑價每邊 0.15%）
ERAS = (('2005–15', '2005-01-01', '2015-12-31'), ('2016–24/11', '2016-01-01', '2024-11-24'), ('2024/11–', '2024-11-25', '2099-12-31'))

import warnings; warnings.filterwarnings('ignore')
try:
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Noto Sans CJK TC', 'Noto Sans CJK JP', 'PingFang TC', 'Heiti TC', 'Arial Unicode MS', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
except Exception:
    plt = None

D = None                                      # 資料（init() 載入）
_MEM = {}                                     # 因子記憶體快取


# ═══════════════════════════ 資料 ═══════════════════════════
class _Data:
    def __init__(self):
        from panel import load as load_panel, twdata_path
        t0 = time.time()
        P = load_panel(['O', 'H', 'L', 'C', 'V', 'AMT', 'AF', 'TRD', 'EMG', 'EX', 'LUL', 'LDL'])
        self.P = P; self.twd = twdata_path()
        self.dates = P['dates']; self.T, self.N = P['C'].shape
        m = P['meta']; self.meta = m
        self.sid = m['stock_id'].astype(str).to_numpy(); self.keys = m['security_key'].astype(str).to_numpy()
        self.name = m['name'].astype(str).to_numpy(); self.mkt = m['market_current'].astype(str).to_numpy()
        self.industry = m['industry'].astype(str).to_numpy()
        dig = pd.Series(self.sid).str.extract(r'(\d)\D*$')[0]
        self.parity = pd.to_numeric(dig, errors='coerce').fillna(0).astype(int).to_numpy() % 2   # 1＝奇數代碼、0＝偶數
        self.valid = np.asarray(P['TRD'], bool) & ~np.asarray(P['EMG'], bool)
        af = np.asarray(P['AF'], np.float64)
        adj = lambda k: np.where(self.valid, np.asarray(P[k], np.float64) * af, np.nan)
        self.O, self.H, self.L, self.C = adj('O'), adj('H'), adj('L'), adj('C')
        self.V = np.where(self.valid, np.asarray(P['V'], np.float32), np.nan).astype(np.float32)
        self.AMT = np.where(self.valid, np.asarray(P['AMT'], np.float32), np.nan).astype(np.float32)
        self.LUL = np.asarray(P['LUL'], bool)
        # 成交用：開盤價向後補（停牌中 → 恢復後第一個開盤），下市後用最後收盤
        Cf = pd.DataFrame(self.C).ffill()
        self.Ofill = pd.DataFrame(self.O).bfill().fillna(Cf).to_numpy()
        self.Cff = Cf.to_numpy()
        idx = P['index']
        self.taiex = idx['TAIEX_P'].reindex(self.dates).ffill().to_numpy()
        self.taiex_tr = idx['TAIEX_TR'].reindex(self.dates).ffill().to_numpy()
        print(f'資料載入完成：{self.dates[0].date()}～{self.dates[-1].date()}，{self.N} 檔，{time.time() - t0:.0f} 秒'
              f'（資料標籤 {P["info"].get("tag")}）')


def init():
    """載入面板（第一次約 30～60 秒）。之後所有函式都用這份資料。"""
    global D
    if D is None: D = _Data()
    return D


def _d():
    if D is None: init()
    return D


# ═══════════════════════════ 因子物件 ═══════════════════════════
class Factor:
    """T×N 的因子矩陣（或 T 長度的大盤序列），可以加減乘除、比較、用 & | ~ 組合。"""
    def __init__(self, a, name):
        self.a = np.asarray(a); self.name = name

    @property
    def is_market(self): return self.a.ndim == 1

    def _arr(self):
        return self.a[:, None] if self.a.ndim == 1 else self.a

    def _op(self, o, f, sym):
        if isinstance(o, Factor):
            b, nm = o._arr(), o.name
        else:
            b, nm = o, repr(o)
        with np.errstate(all='ignore'):
            r = f(self._arr(), b)
        if self.a.ndim == 1 and not (isinstance(o, Factor) and o.a.ndim == 2): r = r[:, 0]
        return Factor(r, f'({self.name} {sym} {nm})')

    __add__ = lambda s, o: s._op(o, np.add, '+'); __sub__ = lambda s, o: s._op(o, np.subtract, '−')
    __mul__ = lambda s, o: s._op(o, np.multiply, '×'); __truediv__ = lambda s, o: s._op(o, np.divide, '÷')
    __radd__ = __add__; __rmul__ = __mul__
    __rsub__ = lambda s, o: Factor(o - s.a, f'({o} − {s.name})')
    __neg__ = lambda s: Factor(-s.a, f'−{s.name}')
    __gt__ = lambda s, o: s._op(o, np.greater, '>'); __ge__ = lambda s, o: s._op(o, np.greater_equal, '≥')
    __lt__ = lambda s, o: s._op(o, np.less, '<'); __le__ = lambda s, o: s._op(o, np.less_equal, '≤')

    def __and__(self, o): return self._op(o, lambda x, y: (x == True) & (y == True), '且')
    def __or__(self, o): return self._op(o, lambda x, y: (x == True) | (y == True), '或')
    def __invert__(self): return Factor(~(self.a == True), f'非({self.name})')
    def between(self, lo, hi): return (self >= lo) & (self <= hi)
    def shift(self, k=1):
        a = np.full_like(self.a, np.nan, dtype=np.float64) if self.a.dtype != bool else np.zeros_like(self.a)
        if k > 0: a[k:] = self.a[:-k]
        elif k < 0: raise ValueError('不可往未來位移（會偷看未來）')
        else: a = self.a.copy()
        return Factor(a, f'{self.name}[前{k}日]')

    def rank(self, univ=None):
        """每天在股池內的百分位（0～1，1＝最大）。"""
        a = np.where(_mask(univ), self.a, np.nan).astype(np.float64)
        r = pd.DataFrame(a).rank(axis=1, pct=True).to_numpy()
        return Factor(r, f'{self.name} 百分位')

    def zscore(self, univ=None):
        a = np.where(_mask(univ), self.a, np.nan).astype(np.float64)
        mu = np.nanmean(a, axis=1, keepdims=True); sd = np.nanstd(a, axis=1, keepdims=True)
        with np.errstate(all='ignore'): return Factor((a - mu) / sd, f'{self.name} z')

    def __repr__(self):
        a = self.a
        if a.dtype == bool and a.ndim == 1: return f'<大盤條件 {self.name}：成立天數 {a.mean():.0%}>'
        if a.dtype == bool: return f'<條件 {self.name}：平均每天 {a.sum() / max(1, a.shape[0]):.1f} 檔成立>'
        fin = np.isfinite(a)
        return f'<因子 {self.name}：有值比例 {fin.mean():.0%}>'


def _mask(univ):
    d = _d()
    if univ is None: return d.valid
    return np.asarray(univ.a if isinstance(univ, Factor) else univ, bool) & d.valid


# ═══════════════════════════ 因子庫 ═══════════════════════════
CATALOG = {}


def _reg(src, desc, **defaults):
    def deco(fn):
        CATALOG[fn.__name__] = dict(src=src, desc=desc, params=defaults, fn=fn); return fn
    return deco


def factors():
    """列出所有因子、來源、參數預設值。"""
    rows = [(v['src'], k, ', '.join(f'{p}={x!r}' for p, x in v['params'].items()), v['desc']) for k, v in CATALOG.items()]
    df = pd.DataFrame(rows, columns=['來源', '名稱', '參數（預設）', '說明']).sort_values(['來源', '名稱'], kind='stable')
    try:
        from IPython.display import display; display(df.style.hide(axis='index'))
    except Exception:
        print(df.to_string(index=False))
    return None


def f(name, **params):
    """取得因子：wb.f('dist_high', n=250)。參數沒給就用預設值。"""
    if name not in CATALOG: raise KeyError(f'沒有因子「{name}」；用 wb.factors() 看清單')
    p = dict(CATALOG[name]['params']); bad = set(params) - set(p)
    if bad: raise KeyError(f'因子 {name} 沒有參數 {sorted(bad)}；可用 {list(p)}')
    p.update(params); key = (name, tuple(sorted(p.items())))
    if key not in _MEM:
        import hashlib
        stamp = str(_d().P['info'].get('built')).replace(':', '').replace(' ', '_')
        fp = CACHE / stamp / 'fac' / (hashlib.md5(repr(key).encode()).hexdigest()[:16] + '.npy')
        if fp.exists(): a = np.load(fp, mmap_mode='r')                 # 硬碟快取（不佔記憶體）
        else:
            t0 = time.time(); a = np.asarray(CATALOG[name]['fn'](**p))
            if a.dtype.kind == 'f': a = a.astype(np.float32)
            fp.parent.mkdir(parents=True, exist_ok=True); np.save(fp, a); a = np.load(fp, mmap_mode='r')
            if time.time() - t0 > 3: print(f'  （{name} 計算 {time.time() - t0:.0f} 秒，存入快取，之後同參數直接讀）')
        _MEM[key] = a
    lab = name + ('(' + ', '.join(f'{k}={v}' for k, v in params.items()) + ')' if params else '')
    return Factor(_MEM[key], lab)


def _roll(A, fn, min_frac=0.8):
    """逐檔只在有效 K 棒上計算（略過停牌／無交易日，不讓缺日打斷滾動窗）。fn(Series)→Series。"""
    d = _d(); out = np.full(A.shape, np.nan)
    for j in range(A.shape[1]):
        ix = np.nonzero(d.valid[:, j] & np.isfinite(A[:, j]))[0]
        if len(ix) < 5: continue
        out[ix, j] = fn(pd.Series(A[ix, j])).to_numpy()
    return out


def _roll_multi(fn):
    """逐檔取有效 K 棒的 O,H,L,C,V 給 fn(df)→Series。"""
    d = _d(); out = np.full((d.T, d.N), np.nan)
    for j in range(d.N):
        ix = np.nonzero(d.valid[:, j] & np.isfinite(d.C[:, j]))[0]
        if len(ix) < 5: continue
        df = pd.DataFrame({'o': d.O[ix, j], 'h': d.H[ix, j], 'l': d.L[ix, j], 'c': d.C[ix, j], 'v': d.V[ix, j]})
        out[ix, j] = fn(df).to_numpy()
    return out


# ── 價格技術 ──
@_reg('價格技術', 'n 根有效 K 棒的報酬', n=20)
def ret(n): return _roll(_d().C, lambda s: s / s.shift(n) - 1)


@_reg('價格技術', '動能：t−n 到 t−skip 的報酬（例 250／20＝12−1 月動能）', n=250, skip=20)
def mom(n, skip): return _roll(_d().C, lambda s: s.shift(skip) / s.shift(n) - 1)


@_reg('價格技術', '距 n 日收盤最高的距離（0＝在高點，−0.05＝低 5%）', n=250)
def dist_high(n): return _roll(_d().C, lambda s: s / s.rolling(n, min_periods=int(n * .8)).max() - 1)


@_reg('價格技術', '距 n 日收盤最低的距離（0＝在低點）', n=250)
def dist_low(n): return _roll(_d().C, lambda s: s / s.rolling(n, min_periods=int(n * .8)).min() - 1)


@_reg('價格技術', 'Williams %R（0＝在 n 日高點、100＝在低點；同 L-165）', n=50)
def wr(n):
    def g(x):
        hh = x.h.rolling(n).max(); ll = x.l.rolling(n).min()
        return (100 * (hh - x.c) / (hh - ll)).where(hh > ll)
    return _roll_multi(g)


@_reg('價格技術', 'ATR ÷ 收盤（波動度）', n=20)
def atrp(n):
    def g(x):
        tr = pd.concat([x.h - x.l, (x.h - x.c.shift()).abs(), (x.l - x.c.shift()).abs()], axis=1).max(axis=1)
        return tr.rolling(n).mean() / x.c
    return _roll_multi(g)


@_reg('價格技術', '收盤距 n 日均線（0.05＝高於均線 5%）', n=20)
def ma_dist(n): return _roll(_d().C, lambda s: s / s.rolling(n).mean() - 1)


@_reg('價格技術', 'n 日均線的 k 日變化率（斜率）', n=60, k=20)
def ma_slope(n, k): return _roll(_d().C, lambda s: (m := s.rolling(n).mean()) / m.shift(k) - 1)


@_reg('價格技術', 'T_ld 近似：(EMA快 − EMA慢) ÷ ATR（ATR 下限＝收盤×floor；與正式 T_ld 可能略有差異）', fast=12, slow=200, atr_n=20, floor=0.005)
def tld(fast, slow, atr_n, floor):
    def g(x):
        tr = pd.concat([x.h - x.l, (x.h - x.c.shift()).abs(), (x.l - x.c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(atr_n).mean().clip(lower=x.c * floor)
        e = x.c.ewm(span=fast, adjust=False).mean() - x.c.ewm(span=slow, adjust=False).mean()
        return (e / atr).where(x.c.expanding().count() >= slow)
    return _roll_multi(g)


@_reg('價格技術', 'RSI（Wilder）', n=14)
def rsi(n):
    def g(s):
        dlt = s.diff(); up = dlt.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-dlt).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
        return 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return _roll(_d().C, g)


@_reg('價格技術', '布林通道寬度 (上軌−下軌)÷均線', n=20, k=2.0)
def bb_width(n, k): return _roll(_d().C, lambda s: 2 * k * s.rolling(n).std() / s.rolling(n).mean())


@_reg('價格技術', 'n 日最高最低區間 ÷ 收盤（越小越收斂）', n=20)
def range_pct(n): return _roll_multi(lambda x: (x.h.rolling(n).max() - x.l.rolling(n).min()) / x.c)


@_reg('價格技術', '量比：近 short 日均量 ÷ 近 long 日均量', short=5, long=60)
def vol_ratio(short, long): return _roll(_d().V, lambda s: s.rolling(short).mean() / s.rolling(long).mean())


@_reg('價格技術', 'n 日平均成交金額（元；流動性）', n=20)
def amt(n): return _roll(_d().AMT, lambda s: s.rolling(n).mean())


@_reg('價格技術', '開盤跳空：開盤 ÷ 前一根收盤 − 1', )
def gap(): return _roll_multi(lambda x: x.o / x.c.shift() - 1)


@_reg('價格技術', '近 n 根中收盤漲幅 ≥ th 的天數（th＝0.095 約等於漲停）', n=20, th=0.095)
def big_up_days(n, th): return _roll(_d().C, lambda s: (s.pct_change() >= th).astype(float).rolling(n).sum())


@_reg('價格技術', '近 n 根中收漲（收盤 > 前一根收盤）的根數（連續性）', n=10)
def up_days(n): return _roll(_d().C, lambda s: (s.diff() > 0).astype(float).rolling(n).sum())


@_reg('價格技術', '近 n 根對數收盤的直線度 R²（帶正負號：+1＝完美直線上漲、−1＝直線下跌）', n=20)
def trend_r2(n):
    def g(s):
        y = np.log(s); x = pd.Series(np.arange(len(s), dtype=float), index=s.index); r = y.rolling(n).corr(x)
        return np.sign(r) * r ** 2
    return _roll(_d().C, g)


@_reg('價格技術', '近 n 根內最深的回檔：收盤 ÷ 前 k 根最高收盤 − 1 的最小值（0＝幾乎沒回檔，−0.08＝最深回 8%）', n=20, k=10)
def pullback(n, k): return _roll(_d().C, lambda s: (s / s.rolling(k, min_periods=2).max() - 1).rolling(n).min())


@_reg('價格技術', '驚喜度：當日漲跌幅 ÷ ATR%（相對自己的波動；2.5＝漲了 2.5 倍日常波動）', n=20)
def ret_z(n): return f('ret', n=1).a / f('atrp', n=n).a


@_reg('價格技術', '布林位置：(收盤 − 均線) ÷ (k × 標準差)；1＝在上軌、0＝在中線、−1＝在下軌', n=20, k=2.0)
def bb_pos(n, k): return _roll(_d().C, lambda s: (s - s.rolling(n).mean()) / (k * s.rolling(n).std()))


@_reg('價格技術', '收盤價（未還原；用來排除低價股）', )
def price_raw(): d = _d(); return np.where(d.valid, np.asarray(d.P['C'], np.float64), np.nan)


# ── 營收（每月 10 日後用上個月，10 日以前用上上個月：避免偷看未公布營收）──
def _rev_monthly():
    if 'rev_m' in _MEM: return _MEM['rev_m']
    d = _d(); r = pd.read_parquet(d.twd / 'derived' / 'month_revenue.parquet')
    r = r[r.security_key.notna() & r.security_key.ne('')]; r['m'] = r.period_end.dt.to_period('M')
    W = r.pivot_table(index='m', columns='security_key', values='revenue', aggfunc='last').astype(float)
    W = W.reindex(pd.period_range(W.index.min(), W.index.max(), freq='M')); W[W <= 0] = np.nan
    _MEM['rev_m'] = W; return W


def _rev_daily(M):
    d = _d(); per = d.dates.to_period('M'); m = np.where(d.dates.day > 10, per - 1, per - 2)
    M = M.copy(); M.columns = M.columns.astype(str)
    return M.reindex(index=pd.PeriodIndex(m, freq='M')).reindex(columns=pd.Index(d.keys)).to_numpy(np.float64)


@_reg('營收', '近 m 個月營收合計的年增率（m＝1 即單月 YoY；m＝3 即 R2）', m=1)
def rev_yoy(m):
    W = _rev_monthly(); s = W.rolling(m, min_periods=m).sum()
    with np.errstate(all='ignore'): return _rev_daily(s / s.shift(12) - 1)


@_reg('營收', '近 m 個月營收合計的月增率（對前 m 個月）', m=1)
def rev_mom(m):
    W = _rev_monthly(); s = W.rolling(m, min_periods=m).sum()
    with np.errstate(all='ignore'): return _rev_daily(s / s.shift(m) - 1)


@_reg('營收', '營收創高 R4：近 m 月合計 ÷ 過去 lookback 個月內最高的 m 月合計 − 1（>0＝創新高；m=3、lookback=24 同 M-120）', m=3, lookback=24)
def rev_high(m, lookback):
    W = _rev_monthly(); s = W.rolling(m, min_periods=m).sum()
    with np.errstate(all='ignore'): return _rev_daily(s / s.shift(1).rolling(lookback, min_periods=lookback // 2).max() - 1)


@_reg('營收', '年增加速：近 m 月年增 − k 個月前的近 m 月年增（m=3、k=3 同 R3）', m=3, k=3)
def rev_accel(m, k):
    W = _rev_monthly(); s = W.rolling(m, min_periods=m).sum()
    with np.errstate(all='ignore'): y = s / s.shift(12) - 1; return _rev_daily(y - y.shift(k))


@_reg('營收', '單月年增驚喜：本月年增相對過去 12 個月年增的 z 分數（同 R5）', )
def rev_surprise():
    W = _rev_monthly()
    with np.errstate(all='ignore'):
        r1 = W / W.shift(12) - 1; mu = r1.shift(1).rolling(12, min_periods=10).mean(); sd = r1.shift(1).rolling(12, min_periods=10).std()
        return _rev_daily((r1 - mu) / sd.where(sd > 0))


# ── 籌碼（資料日收盤後可用 → 訊號日 t 用 ≤ t 的資料）──
def _grid_cached(tag, builder):
    d = _d(); stamp = str(d.P['info'].get('built')).replace(':', '').replace(' ', '_')
    fp = CACHE / stamp / f'{tag}.npy'
    if tag in _MEM: return _MEM[tag]
    if not fp.exists():
        print(f'  第一次建立籌碼資料「{tag}」（約 1～3 分鐘，之後直接讀快取）…', flush=True)
        a = np.asarray(builder()).astype(np.float32); fp.parent.mkdir(parents=True, exist_ok=True); np.save(fp, a); del a
    a = np.load(fp, mmap_mode='r'); _MEM[tag] = a; return a


def _staged_files(name): return sorted((_d().twd / 'staged' / name).glob('*.parquet'))


def _to_grid(df, val):
    from chips import to_grid
    return to_grid(df, val, _d().P).astype(np.float64)


WHO = {'foreign': ['Foreign_Investor', 'Foreign_Dealer_Self'], 'trust': ['Investment_Trust'],
       'dealer': ['Dealer_self', 'Dealer_Hedging'], 'all': None}


def _inst_grid(who):
    def b():
        acc = np.zeros((_d().T, _d().N))
        for fp in _staged_files('TaiwanStockInstitutionalInvestorsBuySell'):
            x = pd.read_parquet(fp, columns=['date', 'stock_id', 'name', 'buy', 'sell'])
            if WHO[who]: x = x[x.name.isin(WHO[who])]
            x['date'] = pd.to_datetime(x.date); x['net'] = x.buy.astype(float) - x.sell.astype(float)
            g = x.groupby(['date', 'stock_id'], as_index=False).net.sum()
            a = _to_grid(g, 'net'); acc += np.nan_to_num(a)
        return np.where(_d().valid, acc, np.nan)
    return _grid_cached(f'inst_{who}', b)


def _shares():
    def b():
        parts = []
        for fp in _staged_files('TaiwanStockShareholding'):
            x = pd.read_parquet(fp, columns=['date', 'stock_id', 'NumberOfSharesIssued', 'ForeignInvestmentSharesRatio'])
            x['date'] = pd.to_datetime(x.date); parts.append(x)
        x = pd.concat(parts)
        sh = pd.DataFrame(_to_grid(x, 'NumberOfSharesIssued')).ffill(limit=10).to_numpy().copy(); sh[~(sh > 0)] = np.nan
        fr = pd.DataFrame(_to_grid(x, 'ForeignInvestmentSharesRatio')).ffill(limit=10).to_numpy()
        return np.stack([sh, fr])
    return _grid_cached('shares_foreign', b)


def _margin():
    def b():
        parts = []
        for fp in _staged_files('TaiwanStockMarginPurchaseShortSale'):
            x = pd.read_parquet(fp, columns=['date', 'stock_id', 'MarginPurchaseTodayBalance', 'MarginPurchaseLimit', 'ShortSaleTodayBalance'])
            x['date'] = pd.to_datetime(x.date); parts.append(x)
        x = pd.concat(parts)
        return np.stack([pd.DataFrame(_to_grid(x, c)).ffill(limit=5).to_numpy() for c in ('MarginPurchaseTodayBalance', 'MarginPurchaseLimit', 'ShortSaleTodayBalance')])
    return _grid_cached('margin', b)


BIG = {'1000': ['more than 1,000,001'], '400': ['400,001-600,000', '600,001-800,000', '800,001-1,000,000', 'more than 1,000,001']}
RETAIL = ['1-999', '1,000-5,000', '5,001-10,000', '10,001-15,000', '15,001-20,000', '20,001-30,000', '30,001-40,000', '40,001-50,000']


def _tdcc():
    """集保股權分散（每週）：資料日後第 2 個交易日起可用，之後沿用到下一筆。"""
    def b():
        d = _d(); groups = [(BIG['1000'], 'percent'), (BIG['400'], 'percent'), (RETAIL, 'percent'), (['total'], 'people')]
        acc = [[] for _ in groups]
        for fp in _staged_files('TaiwanStockHoldingSharesPer'):          # 逐年讀，先彙總再合併（省記憶體）
            x = pd.read_parquet(fp, columns=['date', 'stock_id', 'HoldingSharesLevel', 'people', 'percent'])
            x['date'] = pd.to_datetime(x.date)
            for k, (lv, col) in enumerate(groups):
                acc[k].append(x[x.HoldingSharesLevel.isin(lv)].groupby(['date', 'stock_id'], as_index=False)[col].sum())
            del x
        out = []
        for k, (lv, col) in enumerate(groups):
            g = pd.concat(acc[k], ignore_index=True)
            ti = d.dates.searchsorted(g.date.values) + 2                 # 資料日 → 2 個交易日後可用
            ok = ti < d.T; g = g[ok].copy(); g['date'] = d.dates[ti[ok]]
            g = g.groupby(['date', 'stock_id'], as_index=False)[col].last()
            out.append(pd.DataFrame(_to_grid(g, col)).ffill(limit=15).to_numpy().astype(np.float32))
        return np.stack(out)
    return _grid_cached('tdcc', b)


@_reg('籌碼', '法人 n 日買賣超合計 ÷ 發行股數（%）；who＝all／foreign／trust／dealer；norm＝shares 或 volume（÷ n 日成交量）', who='all', n=20, norm='shares')
def inst_net(who, n, norm):
    net = pd.DataFrame(np.nan_to_num(_inst_grid(who))).rolling(n, min_periods=1).sum().to_numpy()
    if norm == 'volume':
        vol = pd.DataFrame(np.nan_to_num(_d().V)).rolling(n, min_periods=1).sum().to_numpy()
        with np.errstate(all='ignore'): r = net / vol
    else:
        with np.errstate(all='ignore'): r = 100 * net / _shares()[0]
    return np.where(_d().valid, r, np.nan)


@_reg('籌碼', '法人連續買超天數（買超為正，賣超為負；who 同上）', who='foreign')
def inst_streak(who):
    a = np.nan_to_num(_inst_grid(who)); s = np.sign(a); out = np.zeros_like(s)
    for t in range(1, len(s)):
        same = (s[t] == np.sign(out[t - 1])) & (s[t] != 0)
        out[t] = np.where(same, out[t - 1] + s[t], s[t])
    return np.where(_d().valid, out, np.nan)


@_reg('籌碼', '外資持股比例的 n 日變化（百分點）', n=20)
def foreign_hold_chg(n):
    fr = _shares()[1]; return np.where(_d().valid, fr - pd.DataFrame(fr).shift(n).to_numpy(), np.nan)


@_reg('籌碼', '融資餘額 n 日變化 ÷ 發行股數（%；融資單位為張＝1000 股）', n=20)
def margin_chg(n):
    bal = _margin()[0]
    with np.errstate(all='ignore'): r = 100 * 1000 * (bal - pd.DataFrame(bal).shift(n).to_numpy()) / _shares()[0]
    return np.where(_d().valid, r, np.nan)


@_reg('籌碼', '融資使用率（融資餘額 ÷ 融資限額）', )
def margin_use():
    bal, lim, _ = _margin()
    with np.errstate(all='ignore'): return np.where(_d().valid & (lim > 0), bal / lim, np.nan)


@_reg('籌碼', '券資比（融券餘額 ÷ 融資餘額）', )
def short_ratio():
    bal, _, sh = _margin()
    with np.errstate(all='ignore'): return np.where(_d().valid & (bal > 0), sh / bal, np.nan)


@_reg('籌碼', '集保大戶持股比例 weeks 週變化（百分點；level＝1000 張以上或 400 張以上；2010 起）', level='1000', weeks=4)
def big_holder_chg(level, weeks):
    a = _tdcc()[0 if level == '1000' else 1]
    return np.where(_d().valid, a - pd.DataFrame(a).shift(5 * weeks).to_numpy(), np.nan)


@_reg('籌碼', '集保散戶（50 張以下）持股比例 weeks 週變化（百分點；負＝散戶減少）', weeks=4)
def retail_chg(weeks):
    a = _tdcc()[2]; return np.where(_d().valid, a - pd.DataFrame(a).shift(5 * weeks).to_numpy(), np.nan)


@_reg('籌碼', '集保股東人數 weeks 週變化率', weeks=4)
def holders_chg(weeks):
    a = _tdcc()[3]
    with np.errstate(all='ignore'): return np.where(_d().valid, a / pd.DataFrame(a).shift(5 * weeks).to_numpy() - 1, np.nan)


# ── 大盤（T 長度；可和個股條件組合，例：wb.f('dist_high') >= -0.05 & wb.f('mkt_above_ma')）──
@_reg('大盤', '加權指數收盤在 n 日均線之上（用前一日判斷，避免一日前視；True＝之上）', n=200)
def mkt_above_ma(n):
    p = pd.Series(_d().taiex); return (p > p.rolling(n).mean()).shift(1).fillna(False).to_numpy(bool)


@_reg('大盤', '大盤多空點之上（上個月第一個交易日到當日收盤最高＋最低中點；L-155 收盤版）', )
def mkt_bull():
    from L155 import bull_line
    return ~bull_line(_d().taiex, _d().dates)


@_reg('大盤', '加權報酬指數 n 日報酬', n=20)
def mkt_ret(n): p = pd.Series(_d().taiex_tr); return (p / p.shift(n) - 1).to_numpy()


@_reg('大盤', '股池內站上自身 n 日均線的比例（市場廣度；0～1）', n=200)
def mkt_breadth(n):
    C = _d().C; ma = _roll(C, lambda s: s.rolling(n).mean())
    with np.errstate(all='ignore'): return np.nansum(C > ma, axis=1) / np.sum(np.isfinite(ma), axis=1)


# ═══════════════════════════ 股池 ═══════════════════════════
def universe(min_amt_q=0.2, min_price=0, market='all', parity=1, amt_n=20, exclude=None):
    """股池（每天）：20 日平均成交金額 ≥ 全市場 min_amt_q 分位；min_price 未還原價下限；market＝all／twse／tpex；
    parity＝1 只要奇數代碼（探索集，**預設**）、0 只要偶數代碼（確認集）、'all' 全部；exclude＝要排除的代碼清單。
    觀察期（2026-12-11 起）只用奇數代碼；用到偶數會印出警告並在紀錄標記。"""
    if parity is None: parity = 'all'
    if parity in (0, 'all'):
        print('⚠⚠ 這個股池含偶數代碼（確認集）。觀察期請只用奇數（parity=1）；本次查詢會在紀錄中標記「用到確認集」。')
    d = _d(); m = d.valid.copy()
    if min_amt_q:
        a = f('amt', n=amt_n).a; r = pd.DataFrame(np.where(d.valid, a, np.nan)).rank(axis=1, pct=True).to_numpy()
        m &= r >= min_amt_q
    if min_price: m &= f('price_raw').a >= min_price
    if market != 'all': m &= (d.mkt == market)[None, :]
    if parity in (0, 1): m &= (d.parity == parity)[None, :]
    if exclude: m &= ~np.isin(d.sid, [str(x) for x in exclude])[None, :]
    nm = f'股池(成交額≥{min_amt_q:.0%}分位' + (f',價≥{min_price}' if min_price else '') + (f',{market}' if market != 'all' else '') + \
         ({1: ',奇數', 0: ',偶數⚠確認集', 'all': ',全部代碼⚠含確認集'}.get(parity, '')) + ')'
    return Factor(m, nm)


# ═══════════════════════════ 報酬口徑 ═══════════════════════════
def _fwd(h):
    """t 日訊號 → t+1 開盤進、t+1+h 開盤出（還原價；停牌中出場延到恢復後第一個開盤；下市用最後收盤）。"""
    key = ('fwd', h)
    if key not in _MEM:
        d = _d(); E = np.full((d.T, d.N), np.nan); X = np.full((d.T, d.N), np.nan)
        E[:-1] = d.O[1:]                                           # 進場必須真的有開盤
        X[:-(h + 1)] = d.Ofill[h + 1:]
        bad = np.zeros((d.T, d.N), bool); bad[:-1] = d.LUL[1:]     # 隔日漲停鎖死買不到
        with np.errstate(all='ignore'): r = X / E - 1
        r[bad] = np.nan; _MEM[key] = r.astype(np.float32)
    return _MEM[key]


def _fwd_mkt(h):
    p = _d().taiex_tr; r = np.full(len(p), np.nan); r[:-(h + 1)] = p[h + 1:] / p[:-(h + 1)] - 1; return r


def _sample_idx(start, end, sample):
    d = _d(); ds = d.dates; ok = (ds >= pd.Timestamp(start)) & (ds <= pd.Timestamp(end))
    s = pd.Series(np.arange(d.T), index=ds)[ok]
    if sample == 'D': return s.to_numpy()
    if sample == 'W': return s.iloc[::5].to_numpy()
    if sample == 'M': return s.groupby(s.index.to_period('M')).min().to_numpy()
    if sample == 'M11':
        s2 = s[s.index.day > 10]; return s2.groupby(s2.index.to_period('M')).min().to_numpy()
    raise ValueError("sample 只能是 'D'、'W'、'M'、'M11'（每月 10 日後第一個交易日）")


# ═══════════════════════════ 紀錄 ═══════════════════════════
_LAST = []


def _flag(start, end, univ=None):
    e = min(pd.Timestamp(end), _d().dates[-1]); s = pd.Timestamp(start); out = []
    if e >= FORWARD: out.append('用到前瞻保留集（2026-11-14 起）')
    elif e >= HOLDOUT: out.append('用到保留集（2024-11-25 起）')
    if univ is not None and '確認集' in getattr(univ, 'name', ''): out.append('用到確認集（偶數代碼）')
    return '；'.join(out)


def _log(kind, title, params, md, figs):
    ts = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    safe = ''.join(c if c.isalnum() else '_' for c in title)[:40]
    p = RUNS / f'{ts}_{kind}_{safe}'; p.mkdir(parents=True, exist_ok=True)
    (p / 'params.json').write_text(json.dumps(params, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    for i, fg in enumerate(figs):
        fg.savefig(p / f'圖{i + 1}.png', dpi=110, bbox_inches='tight')
    (p / 'summary.md').write_text(md, encoding='utf-8')
    row = pd.DataFrame([dict(時間=ts, 類型=kind, 標題=title, 起=params.get('start'), 迄=params.get('end'), 保留集=params.get('flag', ''), 資料夾=p.name)])
    lf = RUNS / 'log.csv'; row.to_csv(lf, mode='a', header=not lf.exists(), index=False, encoding='utf-8-sig')
    _LAST.append(p); return p


def for_claude(n=3):
    """把最近 n 次分析的摘要合成「給Claude.md」，Windows 會順便複製到剪貼簿，貼到對話即可。"""
    runs = sorted([x for x in RUNS.iterdir() if x.is_dir()])[-n:]
    txt = '# 研發工作台輸出（最近 %d 次）\n\n' % len(runs) + '\n\n---\n\n'.join(
        f'## {r.name}\n\n參數：`{(r / "params.json").read_text(encoding="utf-8")}`\n\n' + (r / 'summary.md').read_text(encoding='utf-8') for r in runs)
    out = RUNS / '給Claude.md'; out.write_text(txt, encoding='utf-8')
    if sys.platform.startswith('win'):
        try:
            subprocess.run(['powershell', '-NoProfile', '-Command', f"Get-Content -Raw -Encoding UTF8 '{out}' | Set-Clipboard"], timeout=20)
            print('已複製到剪貼簿，直接貼到和 Claude 的對話即可。')
        except Exception: pass
    print(f'檔案：{out}'); return str(out)


def _show(df):
    try:
        from IPython.display import display; display(df)
    except Exception: print(df.to_string())


def _md(df):
    try: return df.to_markdown()
    except Exception: return '```\n' + df.to_string() + '\n```'


def _pct(x, d=2): return '' if pd.isna(x) else f'{x * 100:+.{d}f}%'


# ═══════════════════════════ 分析 1：分位數報酬曲線 ═══════════════════════════
def quantiles(F, h=(5, 20, 60), q=10, start='2005-01-01', end='2024-11-24', univ=None, sample='M', excess='universe',
              tails=(-0.10, 0.20), split=True, title=None):
    """因子分 q 組（每個取樣日在股池內排序），看之後 h 日報酬。
    excess：'universe'＝減同日股池平均、'market'＝減加權報酬指數、None＝原始報酬。
    tails：左尾、右尾門檻（以 20 日為準時常用 −10%／+20%；h 不同時請自己調）。split：另列兩個時期與奇偶代碼。"""
    d = _d(); F = F if isinstance(F, Factor) else Factor(F, 'F'); univ = univ if univ is not None else universe()
    um = _mask(univ); idx = _sample_idx(start, end, sample); hs = (h,) if np.isscalar(h) else tuple(h)
    recs = []
    for t in idx:
        x = F.a[t] if F.a.ndim == 2 else np.full(d.N, F.a[t]); m = um[t] & np.isfinite(x.astype(float))
        if m.sum() < q * 5: continue
        j = np.nonzero(m)[0]; rk = pd.Series(x[j].astype(float)).rank(method='first').to_numpy()
        g = np.floor((rk - 1) / len(j) * q).astype(int)
        row = {'t': np.full(len(j), t), 'j': j, 'g': g}
        for hh in hs:
            r = _fwd(hh)[t, j]
            if excess == 'universe': r = r - np.nanmean(r)
            elif excess == 'market': r = r - _fwd_mkt(hh)[t]
            row[hh] = r
        recs.append(pd.DataFrame(row))
    if not recs: print('沒有樣本：期間或股池太小'); return None
    R = pd.concat(recs, ignore_index=True); R['date'] = d.dates[R.t.to_numpy()]; R['par'] = d.parity[R.j.to_numpy()]
    lab = {None: '原始報酬', 'universe': '超額（減股池平均）', 'market': '超額（減加權報酬指數）'}[excess]
    title = title or F.name; flag = _flag(start, end, univ)
    md = [f'### 分位數報酬曲線：{title}\n', f'- 期間 {start}～{end}（{sample} 取樣，{R.t.nunique()} 個取樣日）；{univ.name}；{lab}；組 0＝因子最小、組 {q - 1}＝最大。'
          + (f' **⚠ {flag}**' if flag else '')]
    figs = []
    if plt:
        fig, ax = plt.subplots(1, len(hs), figsize=(4.6 * len(hs), 3.4), squeeze=False)
    for k, hh in enumerate(hs):
        G = R.dropna(subset=[hh]).groupby('g')[hh]
        tab = pd.DataFrame({'平均': G.mean(), '中位數': G.median(), '勝率': G.apply(lambda s: (s > 0).mean()),
                            f'左尾率(≤{tails[0]:.0%})': G.apply(lambda s: (s <= tails[0]).mean()),
                            f'右尾率(≥{tails[1]:.0%})': G.apply(lambda s: (s >= tails[1]).mean()), '樣本數': G.size()})
        tab.index.name = f'{hh} 日｜組'
        sty = tab.copy()
        for c in sty.columns[:-1]: sty[c] = sty[c].map(lambda v: f'{v:.1%}' if '率' in c else _pct(v))
        print(f'\n【之後 {hh} 日 {lab}】'); _show(sty)
        md.append(f'\n**之後 {hh} 日**\n\n' + _md(sty))
        # 頂組 − 底組（每個取樣日）
        sp = R.dropna(subset=[hh]).groupby(['t', 'g'])[hh].mean().unstack()
        s = (sp[q - 1] - sp[0]).dropna()
        tt = s.mean() / (s.std() / np.sqrt(len(s))) if len(s) > 2 else np.nan
        md.append(f'\n頂組 − 底組平均 {_pct(s.mean())}（t {tt:.1f}，{len(s)} 期；取樣期重疊時 t 會高估）')
        print(f'頂組 − 底組平均 {_pct(s.mean())}（t {tt:.1f}，{len(s)} 期）')
        if split:
            rows = []
            for nm, a, b in ERAS:
                for par, pn in ((None, '全部'), (1, '奇數'), (0, '偶數')):
                    X = R[(R.date >= a) & (R.date <= b)].dropna(subset=[hh])
                    if par is not None: X = X[X.par == par]
                    if X.empty: continue
                    gm = X.groupby('g')[hh].mean()
                    rows.append([nm, pn, _pct(gm.get(q - 1)), _pct(gm.get(0)), _pct(gm.get(q - 1, np.nan) - gm.get(0, np.nan)), len(X)])
            st = pd.DataFrame(rows, columns=['時期', '代碼', f'頂組 {hh} 日', f'底組 {hh} 日', '頂 − 底', '樣本']).set_index(['時期', '代碼'])
            _show(st); md.append('\n' + _md(st))
        if plt:
            a = ax[0, k]; m_ = G.mean(); md_ = G.median()
            a.bar(m_.index, m_.values * 100, color='#4C78A8', alpha=.85, label='平均'); a.plot(md_.index, md_.values * 100, 'o-', color='#E45756', label='中位數')
            a.axhline(0, color='#888', lw=.8); a.set_title(f'之後 {hh} 日（%）'); a.set_xlabel('組（左小右大）'); a.legend(fontsize=8)
    if plt:
        fig.suptitle(title + (f'  ⚠ {flag}' if flag else ''), fontsize=10); fig.tight_layout(); figs.append(fig)
        hh = hs[min(1, len(hs) - 1)]
        sp = R.dropna(subset=[hh]).groupby(['date', 'g'])[hh].mean().unstack(); s = (sp[q - 1] - sp[0]).dropna()
        fig2, a2 = plt.subplots(figsize=(9, 2.8)); a2.plot(s.index, s.cumsum() * 100, color='#4C78A8')
        a2.set_title(f'頂組 − 底組 {hh} 日超額的累計（%；取樣期重疊時只看形狀）'); a2.axhline(0, color='#888', lw=.8); figs.append(fig2)
        plt.show()
    p = _log('分位數', title, dict(factor=F.name, h=hs, q=q, start=start, end=end, univ=univ.name, sample=sample, excess=excess, flag=flag), '\n'.join(md), figs)
    print(f'（已存：{p.name}）'); return R


# ═══════════════════════════ 分析 2：條件事件＋出場 ═══════════════════════════
class Exit:
    """出場規則（任一成立就出場）：
    hold＝最多持有幾天；stop＝停損比例（0.08＝跌 8%）；stop_atr＝停損＝進場價 − k×ATR；take＝停利比例；
    trail＝從最高點回落比例；trail_atr＝從最高點回落 k×ATR；when＝出場條件（Factor，收盤成立 → 隔天開盤出）；
    fill＝'close'（收盤觸發 → 隔天開盤出，預設）或 'touch'（盤中觸價，以觸價成交；跳空則以開盤價）。"""
    def __init__(self, hold=20, stop=None, stop_atr=None, take=None, trail=None, trail_atr=None, when=None, fill='close', atr_n=20):
        self.hold, self.stop, self.stop_atr, self.take, self.trail, self.trail_atr = hold, stop, stop_atr, take, trail, trail_atr
        self.when, self.fill, self.atr_n = when, fill, atr_n

    def __repr__(self):
        parts = [f'持有≤{self.hold}日']
        if self.stop: parts.append(f'停損{self.stop:.0%}')
        if self.stop_atr: parts.append(f'停損{self.stop_atr}×ATR')
        if self.take: parts.append(f'停利{self.take:.0%}')
        if self.trail: parts.append(f'回落{self.trail:.0%}出')
        if self.trail_atr: parts.append(f'回落{self.trail_atr}×ATR出')
        if self.when is not None: parts.append(f'條件出場[{self.when.name}]')
        parts.append('盤中觸價' if self.fill == 'touch' else '收盤觸發隔日開盤出')
        return '、'.join(parts)


def _simulate(t, j, ex, atr, W, entry='open'):
    """單筆：t 日訊號、j 檔。entry＝'open'（隔日開盤進）或 'close'（訊號日收盤進）。回傳 (報酬未扣成本, 持有天數, 出場原因, MFE, MAE)。"""
    d = _d(); s = t + 1; E = d.O[s, j] if entry == 'open' else d.C[t, j]
    if not np.isfinite(E): return None
    end = min(d.T - 1, s + ex.hold)
    o, h, l, c = d.O[s:end + 1, j], d.H[s:end + 1, j], d.L[s:end + 1, j], d.C[s:end + 1, j]
    a = atr[t, j] * E if np.isfinite(atr[t, j]) else np.nan
    stop = -np.inf; tgt = np.inf
    if ex.stop: stop = max(stop, E * (1 - ex.stop))
    if ex.stop_atr and np.isfinite(a): stop = max(stop, E - ex.stop_atr * a)
    if ex.take: tgt = E * (1 + ex.take)
    peak = E; mfe = 0.0; mae = 0.0
    for k in range(len(c)):
        i = s + k
        if not np.isfinite(c[k]): continue
        if ex.fill == 'touch':
            if np.isfinite(o[k]) and (o[k] <= stop or o[k] >= tgt):
                return o[k] / E - 1, k, '停損(跳空)' if o[k] <= stop else '停利(跳空)', mfe, mae
            tr_stop = stop
            if ex.trail: tr_stop = max(tr_stop, peak * (1 - ex.trail))
            if ex.trail_atr and np.isfinite(a): tr_stop = max(tr_stop, peak - ex.trail_atr * a)
            if l[k] <= tr_stop: return tr_stop / E - 1, k + 1, ('停損' if tr_stop == stop else '移動出場'), mfe, min(mae, l[k] / E - 1)
            if h[k] >= tgt: return tgt / E - 1, k + 1, '停利', max(mfe, h[k] / E - 1), mae
        mfe = max(mfe, h[k] / E - 1 if np.isfinite(h[k]) else mfe); mae = min(mae, l[k] / E - 1 if np.isfinite(l[k]) else mae)
        peak = max(peak, h[k] if ex.fill == 'touch' else c[k])
        why = None
        if ex.fill == 'close':
            tr_stop = stop
            if ex.trail: tr_stop = max(tr_stop, peak * (1 - ex.trail))
            if ex.trail_atr and np.isfinite(a): tr_stop = max(tr_stop, peak - ex.trail_atr * a)
            if c[k] <= tr_stop: why = '停損' if tr_stop == stop else '移動出場'
            elif c[k] >= tgt: why = '停利'
        if why is None and W is not None and W[i, j]: why = '條件出場'
        if why is None and k + 1 >= ex.hold: why = '持有到期'
        if why:
            x = d.Ofill[i + 1, j] if i + 1 < d.T else c[k]
            return x / E - 1, k + 1, why, mfe, mae
    return d.Cff[end, j] / E - 1, len(c), '資料結束', mfe, mae


def events(cond, exit=None, start='2005-01-01', end='2024-11-24', univ=None, cooldown=20, cost=COST, baseline=True,
           max_per_day=None, rank_by=None, seed=0, title=None, entry='open'):
    """條件事件：cond 成立的那天收盤後 → 隔天開盤進場（entry='close'：當天收盤進場，收漲停者視為買不到而剔除），依 exit 出場。
    cooldown＝同一檔出現事件後 n 天內不再計；max_per_day＋rank_by＝同一天最多取幾檔（依 rank_by 由大到小）；
    baseline＝同一天在股池內隨機挑股票、用同樣出場規則做對照。"""
    d = _d(); ex = exit or Exit(); univ = univ if univ is not None else universe()
    C = np.asarray(cond.a if isinstance(cond, Factor) else cond, bool)
    if C.ndim == 1: raise ValueError('事件條件必須是個股層級（T×N）；大盤條件請用 & 和個股條件組合')
    um = _mask(univ); C = C & um
    ti0, ti1 = d.dates.searchsorted(pd.Timestamp(start)), d.dates.searchsorted(pd.Timestamp(end), 'right') - 1
    atr = f('atrp', n=ex.atr_n).a; W = None if ex.when is None else np.asarray(ex.when.a if ex.when.a.ndim == 2 else np.broadcast_to(ex.when.a[:, None], (d.T, d.N)), bool)
    rk = None if rank_by is None else rank_by.a
    last = np.full(d.N, -10 ** 9); rows = []; rng = np.random.default_rng(seed); base = []
    for t in range(max(ti0, 1), min(ti1, d.T - 2) + 1):
        js = np.nonzero(C[t])[0]
        if len(js) == 0: continue
        js = js[t - last[js] > cooldown]
        if max_per_day and len(js) > max_per_day:
            js = js[np.argsort(-np.nan_to_num(rk[t, js], nan=-np.inf))[:max_per_day]] if rk is not None else rng.choice(js, max_per_day, replace=False)
        if entry == 'close':
            lim = 0.065 if d.dates[t] < pd.Timestamp('2015-06-01') else 0.095
            rt = d.C[t, js] / d.Cff[t - 1, js] - 1; js = js[~(rt >= lim) & np.isfinite(d.C[t, js])]
        elif d.LUL[t + 1, js].any(): js = js[~d.LUL[t + 1, js]]
        for j in js:
            r = _simulate(t, j, ex, atr, W, entry)
            if r is None: continue
            last[j] = t; rows.append((t, j) + r)
        if baseline and len(js):
            pool = np.nonzero(um[t] & (np.isfinite(d.C[t]) if entry == 'close' else (np.isfinite(d.O[t + 1]) & ~d.LUL[t + 1])))[0]
            for j in rng.choice(pool, min(len(js), len(pool)), replace=False) if len(pool) else []:
                r = _simulate(t, j, ex, atr, W, entry)
                if r is not None: base.append((t, j) + r)
    cols = ['t', 'j', '報酬', '持有天數', '出場原因', 'MFE', 'MAE']
    T_ = pd.DataFrame(rows, columns=cols); B_ = pd.DataFrame(base, columns=cols)
    if T_.empty: print('沒有事件'); return None
    for X in (T_, B_):
        if X.empty: continue
        X['淨報酬'] = X['報酬'] - cost; X['日期'] = d.dates[X.t.to_numpy()]; X['代碼'] = d.sid[X.j.to_numpy()]
        X['名稱'] = d.name[X.j.to_numpy()]; X['奇偶'] = np.where(d.parity[X.j.to_numpy()] == 1, '奇', '偶'); X['年'] = X['日期'].dt.year
    title = title or (cond.name if isinstance(cond, Factor) else '事件'); flag = _flag(start, end, univ)

    def stats(X):
        if X.empty: return {}
        r = X['淨報酬']; w = r[r > 0]; lo = r[r <= 0]
        return {'筆數': len(X), '平均': r.mean(), '中位數': r.median(), '勝率': (r > 0).mean(), '平均賺': w.mean(), '平均賠': lo.mean(),
                '賺賠比': (w.mean() / -lo.mean()) if len(lo) and lo.mean() < 0 else np.nan, '最差 5%': r.quantile(.05), '最好 5%': r.quantile(.95),
                '平均持有天數': X['持有天數'].mean(), '平均 MFE': X['MFE'].mean(), '平均 MAE': X['MAE'].mean()}
    S = pd.DataFrame({'事件': stats(T_), '隨機對照': stats(B_)})
    fmt = S.copy().astype(object)
    for k_ in fmt.index:
        for c_ in fmt.columns:
            v = S.loc[k_, c_]
            fmt.loc[k_, c_] = '' if pd.isna(v) else (f'{v:.0f}' if k_ == '筆數' else f'{v:.1f}' if k_ in ('平均持有天數', '賺賠比') else (f'{v:.0%}' if k_ == '勝率' else _pct(v)))
    yrs = (pd.Timestamp(min(pd.Timestamp(end), d.dates[-1])) - pd.Timestamp(start)).days / 365.25
    print(f'事件：{title}\n進場：{"訊號日收盤（收漲停者剔除）" if entry == "close" else "隔日開盤（隔日漲停鎖死剔除）"}；出場：{ex!r}；成本來回 {cost:.2%}；每年約 {len(T_) / max(yrs, .1):.0f} 筆' + (f'\n⚠ {flag}' if flag else '')); _show(fmt)
    md = [f'### 條件事件：{title}\n', f'- 期間 {start}～{end}；{univ.name}；冷卻 {cooldown} 日；進場：{"訊號日收盤" if entry == "close" else "隔日開盤"}；出場：{ex!r}；成本來回 {cost:.2%}' + (f'；**⚠ {flag}**' if flag else ''), '\n' + _md(fmt)]
    # 時期 × 奇偶
    rows2 = []
    for nm, a, b in ERAS:
        for par in ('全部', '奇', '偶'):
            X = T_[(T_['日期'] >= a) & (T_['日期'] <= b)]; Y = B_[(B_['日期'] >= a) & (B_['日期'] <= b)] if not B_.empty else B_
            if par != '全部':
                X = X[X['奇偶'] == par]; Y = Y[Y['奇偶'] == par] if not Y.empty else Y
            if X.empty: continue
            rows2.append([nm, par, len(X), _pct(X['淨報酬'].mean()), _pct(X['淨報酬'].median()), f"{(X['淨報酬'] > 0).mean():.0%}",
                          _pct(Y['淨報酬'].mean()) if not Y.empty else '', _pct(X['淨報酬'].mean() - Y['淨報酬'].mean()) if not Y.empty else ''])
    st = pd.DataFrame(rows2, columns=['時期', '代碼', '筆數', '平均', '中位數', '勝率', '隨機平均', '事件 − 隨機']).set_index(['時期', '代碼'])
    _show(st); md.append('\n' + _md(st))
    why = pd.crosstab(T_['出場原因'], 'n')['n']; why = (why / why.sum()).map(lambda v: f'{v:.0%}')
    md.append('\n出場原因：' + '、'.join(f'{k} {v}' for k, v in why.items()))
    print('出場原因：' + '、'.join(f'{k} {v}' for k, v in why.items()))
    figs = []
    if plt:
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
        lo_, hi_ = np.nanpercentile(T_['淨報酬'], [1, 99]); bins = np.linspace(lo_, hi_, 50)
        ax[0].hist(T_['淨報酬'] * 100, bins=bins * 100, alpha=.75, color='#4C78A8', label='事件', density=True)
        if not B_.empty: ax[0].hist(B_['淨報酬'] * 100, bins=bins * 100, alpha=.45, color='#E45756', label='隨機', density=True)
        ax[0].axvline(0, color='#555', lw=.8); ax[0].set_title('每筆淨報酬分布（%）'); ax[0].legend(fontsize=8)
        yy = T_.groupby('年')['淨報酬'].mean() * 100; ax[1].bar(yy.index, yy.values, color=np.where(yy.values >= 0, '#4C78A8', '#E45756'))
        if not B_.empty:
            yb = B_.groupby('年')['淨報酬'].mean() * 100; ax[1].plot(yb.index, yb.values, 'k.', label='隨機'); ax[1].legend(fontsize=8)
        ax[1].set_title('逐年每筆平均（%）'); ax[1].axhline(0, color='#555', lw=.8)
        ax[2].scatter(T_['MAE'] * 100, T_['淨報酬'] * 100, s=4, alpha=.3, color='#4C78A8'); ax[2].set_xlabel('持有中最大不利 MAE（%）'); ax[2].set_ylabel('淨報酬（%）')
        ax[2].set_title('MAE vs 結果（看停損該放哪）'); ax[2].axhline(0, color='#555', lw=.8)
        fig.suptitle(title + (f'  ⚠ {flag}' if flag else ''), fontsize=10); fig.tight_layout(); figs.append(fig); plt.show()
    p = _log('事件', title, dict(cond=title, exit=repr(ex), start=start, end=end, univ=univ.name, cooldown=cooldown, cost=cost, flag=flag, entry=entry,
                                max_per_day=max_per_day, rank_by=None if rank_by is None else rank_by.name), '\n'.join(md), figs)
    print(f'（已存：{p.name}）')
    T_.attrs['baseline'] = B_; return T_


# ═══════════════════════════ 輔助工具 ═══════════════════════════
def ic(F, h=20, start='2005-01-01', end='2024-11-24', univ=None, sample='M', title=None):
    """資訊係數：每個取樣日，因子與之後 h 日報酬的排序相關；看平均、t、逐年。"""
    d = _d(); univ = univ if univ is not None else universe(); um = _mask(univ); r = _fwd(h); out = {}
    for t in _sample_idx(start, end, sample):
        x = F.a[t]; m = um[t] & np.isfinite(x.astype(float)) & np.isfinite(r[t])
        if m.sum() > 30: out[d.dates[t]] = pd.Series(x[m].astype(float)).corr(pd.Series(r[t, m]), method='spearman')
    s = pd.Series(out); tt = s.mean() / (s.std() / np.sqrt(len(s)))
    yr = s.groupby(s.index.year).mean()
    title = title or F.name; flag = _flag(start, end, univ)
    print(f'{title}：IC 平均 {s.mean():+.3f}（t {tt:.1f}，{len(s)} 期；IC 為正＝因子大的之後漲較多）' + (f'  ⚠ {flag}' if flag else ''))
    md = f'### IC：{title}\n\n平均 {s.mean():+.3f}（t {tt:.1f}，{len(s)} 期，之後 {h} 日）\n\n逐年：' + '、'.join(f'{y} {v:+.3f}' for y, v in yr.items())
    figs = []
    if plt:
        fig, a = plt.subplots(figsize=(9, 2.6)); a.bar(yr.index, yr.values, color=np.where(yr.values >= 0, '#4C78A8', '#E45756'))
        a.set_title(f'{title}：逐年平均 IC（之後 {h} 日）'); a.axhline(0, color='#555', lw=.8); figs.append(fig); plt.show()
    _log('IC', title, dict(factor=F.name, h=h, start=start, end=end, univ=univ.name, sample=sample, flag=flag), md, figs)
    return s


def corr(*Fs, start='2016-01-01', end='2024-11-24', univ=None, sample='M'):
    """多個因子之間的平均橫斷面排序相關（看是不是同一件事，避免重複計算）。"""
    d = _d(); univ = univ if univ is not None else universe(); um = _mask(univ); n = len(Fs)
    acc = np.zeros((n, n)); cnt = 0
    for t in _sample_idx(start, end, sample):
        X = pd.DataFrame({i: F.a[t] for i, F in enumerate(Fs)})[um[t]].astype(float).dropna()
        if len(X) > 30: acc += X.corr(method='spearman').to_numpy(); cnt += 1
    M = pd.DataFrame(acc / max(cnt, 1), index=[F.name for F in Fs], columns=[F.name for F in Fs]).round(2)
    _show(M); return M


def snapshot(F, date, top=20, univ=None, ascending=False, extra=None):
    """某一天因子最大（或最小）的股票清單，順便列出之後 5／20／60 日報酬（看得到就列，方便檢查訊號長什麼樣）。"""
    d = _d(); t = d.dates.searchsorted(pd.Timestamp(date)); t = min(t, d.T - 1)
    m = _mask(univ if univ is not None else universe())[t]; x = F.a[t].astype(float)
    j = np.nonzero(m & np.isfinite(x))[0]; j = j[np.argsort(x[j])]; j = j[:top] if ascending else j[::-1][:top]
    df = pd.DataFrame({'代碼': d.sid[j], '名稱': d.name[j], '產業': d.industry[j], F.name: x[j]})
    for k, G in (extra or {}).items(): df[k] = G.a[t, j]
    for hh in (5, 20, 60): df[f'之後{hh}日'] = [_pct(v) for v in _fwd(hh)[t, j]]
    print(f'{d.dates[t].date()}' + (f'  ⚠ {_flag(d.dates[t], d.dates[t])}' if _flag(d.dates[t], d.dates[t]) else '')); _show(df.reset_index(drop=True))
    return df


def coverage(F, univ=None):
    """因子每年在股池內有值的比例（檢查資料從哪一年開始有）。"""
    d = _d(); m = _mask(univ if univ is not None else universe()); a = F.a if F.a.ndim == 2 else np.broadcast_to(F.a[:, None], m.shape)
    fin = np.isfinite(a.astype(float)) & m
    s = pd.Series(fin.sum(axis=1) / np.maximum(m.sum(axis=1), 1), index=d.dates).groupby(d.dates.year).mean()
    print(F.name); _show(s.map(lambda v: f'{v:.0%}').to_frame('有值比例').T); return s


def history():
    """列出所有分析紀錄（含是否用到保留集）。"""
    lf = RUNS / 'log.csv'
    if not lf.exists(): print('還沒有紀錄'); return None
    df = pd.read_csv(lf, encoding='utf-8-sig'); _show(df.tail(50)); return df


def observe(問題, 判斷, 數字='', 定義='', 試了幾種=1, 角度='', 資料='奇數 2005～2024-11', 來源=None):
    """新增一筆觀察到 lab/OBSERVATIONS.md（觀察期規則見該檔）。判斷：'值得測'、'雜訊'、'待重看'。
    來源沒給就用最近一次工作台查詢的資料夾。例：
    wb.observe('勻速股第一次回檔有超額嗎', '待重看', 數字='+2.98%（t 4.0）', 定義='…', 試了幾種=4, 角度='M-473')"""
    import re as _re, datetime as _dt
    fp = LAB / 'OBSERVATIONS.md'; txt = fp.read_text(encoding='utf-8')
    n = max([int(x) for x in _re.findall(r'^## O-(\d+)', txt, _re.M)] + [0]) + 1
    if 來源 is None:
        runs = sorted((LAB / 'workbench' / 'runs').glob('2*')) if (LAB / 'workbench' / 'runs').exists() else []
        來源 = runs[-1].name if runs else ''
    if 判斷 not in ('值得測', '雜訊', '待重看'): print('提醒：判斷建議用「值得測／雜訊／待重看」')
    ent = (f"\n## O-{n:03d}（{_dt.date.today()}）：{問題}\n- 定義：{定義}\n- 資料：{資料}\n- 試了幾種：{試了幾種}\n"
           f"- 數字：{數字}\n- 判斷：{判斷}\n- 角度：{角度}\n- 來源：{來源}\n")
    fp.write_text(txt.rstrip('\n') + '\n' + ent, encoding='utf-8')
    print(f'已新增 O-{n:03d} 到 lab/OBSERVATIONS.md（記得 git 提交：lab\\save.sh 或請 Claude 提交）')
    return f'O-{n:03d}'
