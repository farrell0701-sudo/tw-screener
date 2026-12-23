# L-309 獨立複核（第一階段：只依 lab/review/L309R_spec.md 從頭重做；未讀研究者程式與結果）
# 用法：python L309R.py factors | test | run <版本> | report
# 快取與結果：/home/claude/review_L309/（不入庫）。所有價格在載入時就截到 2024-12-31，之後的報酬不會被計算。
import sys, json, re, time
from pathlib import Path
import numpy as np, pandas as pd

LAB = Path(__file__).resolve().parents[1]
OUT = Path('/home/claude/review_L309'); OUT.mkdir(exist_ok=True)
TWD = Path('/home/claude/tw-data-v1.1.1')
START, END = pd.Timestamp('2005-01-01'), pd.Timestamp('2024-12-31')

FEE, TAX, SLIP = 0.00085, 0.003, 0.0030
BUYC, SELLC = FEE + SLIP, FEE + TAX + SLIP
SKIP = 0.20

VERSIONS = {   # 名稱：(股池, 改良?, c, x)
    'all_base': ('all', False, None, None),
    'all_main': ('all', True, 0.50, 0.025),
    'all_c40': ('all', True, 0.40, 0.025),
    'all_c60': ('all', True, 0.60, 0.025),
    'all_x20': ('all', True, 0.50, 0.020),
    'all_x30': ('all', True, 0.50, 0.030),
    'even_base': ('even', False, None, None),
    'even_main': ('even', True, 0.50, 0.025),
}


# ───────────────────────── 因子 ─────────────────────────
def load_base():
    for p in ('kit', 'core', 'data'): sys.path.insert(0, str(LAB / p))
    from data import Base
    return Base()


def rebalance_days(dates):
    """每月第一個日期 >10 日的交易日。"""
    s = pd.Series(np.arange(len(dates)), index=dates)
    s = s[s.index.day > 10]
    return s.groupby([s.index.year, s.index.month]).first().to_numpy()


def revenue_factors(keys):
    """回傳 (月份索引 PeriodIndex, R4[月×N], R5[月×N])。"""
    r = pd.read_parquet(TWD / 'derived' / 'month_revenue.parquet', columns=['security_key', 'period_end', 'revenue'])
    r = r[r['security_key'].notna() & (r['security_key'].astype(str).str.strip() != '')]
    r = r.drop_duplicates(['security_key', 'period_end'], keep='last').copy()
    r['m'] = pd.PeriodIndex(r['period_end'], freq='M')
    r['revenue'] = r['revenue'].astype(float).where(r['revenue'] > 0)
    w = r.pivot_table(index='m', columns='security_key', values='revenue', aggfunc='last')
    w = w.reindex(index=pd.period_range(w.index.min(), w.index.max(), freq='M'), columns=keys)
    s3 = w.rolling(3, min_periods=3).sum()
    R4 = s3 / s3.shift(1).rolling(24, min_periods=12).max() - 1
    y = w / w.shift(12) - 1
    py = y.shift(1)
    sd = py.rolling(12, min_periods=10).std(ddof=1)
    # 標準差 0（含浮點殘差）視為缺值
    sd = sd.where(sd > 1e-12)
    R5 = (y - py.rolling(12, min_periods=10).mean()) / sd
    return w.index, R4.to_numpy(float), R5.to_numpy(float)


def roll_mean(x, n):
    c = np.cumsum(np.insert(x, 0, 0.0)); o = np.full(len(x), np.nan)
    if len(x) >= n: o[n - 1:] = (c[n:] - c[:-n]) / n
    return o


def factors():
    t0 = time.time()
    B = load_base()
    dates_all = B.dates
    T = int((dates_all <= END).sum()); dates = dates_all[:T]; N = B.N
    valid_full = np.asarray(B.F['VALID'], bool)
    # 最後有效日需要看整個面板（只用有效旗標，不碰價格）
    anyv = valid_full.any(0)
    last_valid = np.where(anyv, B.T - 1 - valid_full[::-1].argmax(0), -1).astype(np.int64)
    V = valid_full[:T].copy(); del valid_full
    C = np.asarray(B.F['CA'][:T], np.float64); O = np.asarray(B.F['OA'][:T], np.float64)
    H = np.asarray(B.F['HA'][:T], np.float64); L = np.asarray(B.F['LA'][:T], np.float64)
    AMT = np.asarray(B.P['AMT'][:T], np.float64)
    keys = B.keys; sid = B.P['meta']['stock_id'].astype(str).to_numpy()
    assert np.isfinite(C[V]).all() and (C[V] > 0).all()
    print('有效日中 H/L 缺值', (~np.isfinite(H[V])).sum(), (~np.isfinite(L[V])).sum(), '開盤缺值', (~np.isfinite(O[V])).sum(), '開盤<=0', (O[V] <= 0).sum())

    cnt = V.cumsum(0)
    amt20 = np.full((T, N), np.nan); wr = np.full((T, N), np.nan); atrp = np.full((T, N), np.nan)
    for j in range(N):
        i = np.flatnonzero(V[:, j])
        if len(i) < 20: continue
        c, h, l = C[i, j], H[i, j], L[i, j]
        amt20[i, j] = roll_mean(AMT[i, j], 20)
        pc = np.concatenate([[np.nan], c[:-1]])
        tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
        atrp[i, j] = pd.Series(tr).rolling(20, min_periods=20).mean().to_numpy() / c
        if len(i) >= 50:
            hh = pd.Series(h).rolling(50, min_periods=50).max().to_numpy()
            ll = pd.Series(l).rolling(50, min_periods=50).min().to_numpy()
            with np.errstate(all='ignore'):
                w = (hh - c) / (hh - ll) * 100
            wr[i, j] = np.where(hh > ll, w, np.nan)
    elig = V & (cnt >= 250)
    U = np.zeros((T, N), bool)
    for t in range(T):
        e = elig[t]
        if e.any():
            q = np.percentile(amt20[t, e], 20)
            U[t] = e & (amt20[t] >= q)
    try:
        u2 = np.asarray(B.get('U')[:T], bool)
        m = dates >= START
        a, b = U[m], u2[m]
        print(f'U 一致率：交集/聯集 {(a & b).sum() / (a | b).sum():.6f}；自算 {a.sum()}、對方 {b.sum()}、只有自算 {(a & ~b).sum()}、只有對方 {(b & ~a).sum()}')
    except Exception as e:
        print('U 比對失敗', repr(e))

    # 前收（無效日沿用前一有效收盤）
    Cv = np.where(V, C, np.nan)
    Cff = pd.DataFrame(Cv).ffill().to_numpy()

    midx, R4m, R5m = revenue_factors(keys)
    rb = rebalance_days(dates)
    rb = rb[dates[rb] >= START]
    K = len(rb)
    f = {k: np.full((K, N), np.nan) for k in ('R4', 'R5', 'WR', 'DH', 'ATRP', 'PUB')}
    fU = np.zeros((K, N), bool)
    for k, t in enumerate(rb):
        d = dates[t]
        lag = 1 if d.day > 10 else 2
        p = d.to_period('M') - lag
        mi = midx.get_loc(p)
        f['R4'][k], f['R5'][k] = R4m[mi], R5m[mi]
        f['WR'][k] = wr[t]; f['ATRP'][k] = atrp[t]
        win = Cv[max(0, t - 249): t + 1]
        ok = np.isfinite(win).any(0)
        mx = np.full(N, np.nan); mx[ok] = np.nanmax(win[:, ok], 0)
        f['DH'][k] = Cv[t] / mx - 1
        first = pd.Timestamp(d.year, d.month, 1)
        s = int((dates <= first).sum()) - 1
        assert 0 <= s < t and dates[s] <= first < dates[s + 1]
        f['PUB'][k] = Cff[t] / Cff[s] - 1
        fU[k] = U[t]
    LUL = np.asarray(B.P['LUL'][:T], bool); LDL = np.asarray(B.P['LDL'][:T], bool); OS = np.asarray(B.P['OSUS'][:T], bool)
    has_o = np.isfinite(O) & (O > 0)
    np.savez(OUT / 'signals.npz', rb=rb, U=fU, **f)
    np.save(OUT / 'O.npy', np.where(has_o, O, np.nan)); np.save(OUT / 'C.npy', Cv); np.save(OUT / 'Cff.npy', Cff)
    np.save(OUT / 'cansell.npy', V & has_o & ~LDL); np.save(OUT / 'canbuy.npy', V & has_o & ~LUL & ~OS)
    np.save(OUT / 'valid.npy', V)
    np.savez(OUT / 'misc.npz', dates=dates.values.astype('datetime64[D]'), keys=keys.astype(str), sid=sid.astype(str), last_valid=last_valid)
    print('完成', K, '次換股', dates[rb[0]].date(), dates[rb[-1]].date(), f'{time.time() - t0:.0f}s')


# ───────────────────────── 名單與權重 ─────────────────────────
def pct_rank(x):
    """同組百分位＝平均名次 ÷ 有值檔數；缺值＝0.5。"""
    s = pd.Series(x); n = s.notna().sum()
    return (s.rank(method='average') / n).fillna(0.5).to_numpy() if n else np.full(len(x), 0.5)


def build_lists(S, sid, pool, improved, c):
    """每次換股的名單（股票索引陣列）。"""
    even = np.array([int(re.sub(r'\D', '', s) or -1) % 2 == 0 for s in sid])
    out = []
    for k in range(len(S['rb'])):
        r4 = S['R4'][k]; u = S['U'][k] & np.isfinite(r4)
        if u.sum() <= 50: out.append(np.array([], int)); continue
        q = np.percentile(r4[u], 90)
        with np.errstate(invalid='ignore'):
            ix = np.flatnonzero(u & (r4 >= q) & (S['WR'][k] < 20) & (S['DH'][k] >= -0.05))
        if pool == 'even': ix = ix[even[ix]]
        if improved and len(ix) >= 4:
            a, b = pct_rank(S['R5'][k][ix]), pct_rank(S['PUB'][k][ix])
            ix = ix[~((a <= c) & (b <= c))]
        out.append(ix)
    return out


def weights(ix, atrp, improved, x, M):
    n = len(ix)
    if n == 0: return np.zeros(0)
    if not improved: return np.full(n, 1.0 / max(n, M))
    a = np.where(np.isfinite(atrp), atrp, 0.03)
    k = np.minimum(1.0, x / np.maximum(a, 0.008))
    return np.minimum(k / k.sum() * min(1.0, n / M), 1.25 / M)


# ───────────────────────── 撮合引擎（E1b） ─────────────────────────
class Market:
    def __init__(s, O, C, Cff, cansell, canbuy, last_valid):
        s.O, s.C, s.Cff, s.cansell, s.canbuy, s.last = O, C, Cff, cansell, canbuy, last_valid


def simulate(mk, targets, d0, d1, buyc=BUYC, sellc=SELLC, log=None):
    """targets：{執行日 d: (股票索引, 權重)}，d＝換股日的次一交易日。回傳 d0..d1 每日收盤淨值（期初 1）。"""
    cash = 1.0
    units = {}             # 股票 → 單位數（還原價口徑）
    sell_q, buy_q = {}, {}   # 未完成賣單（單位數）、買單（金額）
    nav = np.empty(d1 - d0 + 1)
    ids = np.zeros(0, int); u = np.zeros(0); dirty = True
    for d in range(d0, d1 + 1):
        # 下市出清：超過最後有效日
        gone = [j for j in units if mk.last[j] < d]
        for j in gone:
            q = units.pop(j); px = mk.Cff[mk.last[j], j]
            cash += q * px * (1 - sellc); sell_q.pop(j, None); buy_q.pop(j, None); dirty = True
            if log is not None: log.append((d, j, 'DELIST', q, px))
        if d in targets:
            ix, w = targets[d]
            opx = {}
            for j in set(units) | set(ix.tolist()):
                o = mk.O[d, j] if mk.cansell[d, j] or mk.canbuy[d, j] or np.isfinite(mk.C[d, j]) else np.nan
                opx[j] = o if np.isfinite(o) else mk.Cff[d - 1, j]
            eq = cash + sum(q * opx[j] for j, q in units.items())
            tgt = {int(j): float(wt) * eq for j, wt in zip(ix, w) if wt > 0}
            sell_q, buy_q = {}, {}
            for j, q in units.items():
                val = q * opx[j]; tv = tgt.get(j, 0.0)
                if tv <= 0: sell_q[j] = q
                elif val > tv: sell_q[j] = q * (1 - tv / val)
            for j, tv in tgt.items():
                diff = tv - units.get(j, 0.0) * opx[j]
                if diff > 0: buy_q[j] = diff
            if log is not None: log.append((d, -1, 'REBAL', eq, cash))
        if sell_q:
            for j in [j for j in sell_q if mk.cansell[d, j]]:
                q = sell_q.pop(j); px = mk.O[d, j]
                cash += q * px * (1 - sellc)
                left = units[j] - q
                if left <= units[j] * 1e-12: units.pop(j)
                else: units[j] = left
                dirty = True
                if log is not None: log.append((d, j, 'SELL', q, px))
        if buy_q and cash > 1e-12:
            ex = [j for j in buy_q if mk.canbuy[d, j]]
            if ex:
                need = sum(buy_q[j] for j in ex) * (1 + buyc)
                f = min(1.0, cash / need)
                for j in ex:
                    amt = buy_q[j] * f; px = mk.O[d, j]
                    units[j] = units.get(j, 0.0) + amt / px
                    if log is not None: log.append((d, j, 'BUY', amt / px, px))
                    if f >= 1.0: buy_q.pop(j)
                    else: buy_q[j] -= amt
                cash = cash - need * f if f < 1.0 or need < cash else 0.0
                cash = max(cash, 0.0) if cash > -1e-9 else cash
                assert cash >= 0
                dirty = True
        if dirty:
            ids = np.fromiter(units.keys(), int, len(units)); u = np.fromiter(units.values(), float, len(units)); dirty = False
        nav[d - d0] = cash + (u @ mk.Cff[d, ids] if len(ids) else 0.0)
    return nav


# ───────────────────────── 測試 ─────────────────────────
def test():
    ok = lambda name, c: print(('通過  ' if c else '失敗  ') + name) or (None if c else sys.exit(1))
    # 1) 手算：兩檔等權、無成本。第 1 日開盤各 50%，A 10→11，B 20→18
    def mkm(O, C, valid=None, lul=None, ldl=None, last=None):
        O, C = np.array(O, float), np.array(C, float); T, N = C.shape
        v = np.ones((T, N), bool) if valid is None else np.array(valid, bool)
        lu = np.zeros((T, N), bool) if lul is None else np.array(lul, bool)
        ld = np.zeros((T, N), bool) if ldl is None else np.array(ldl, bool)
        Cv = np.where(v, C, np.nan)
        return Market(O, Cv, pd.DataFrame(Cv).ffill().to_numpy(), v & ~ld, v & ~lu, np.full(N, T + 99) if last is None else np.array(last))
    A = lambda *a: np.array(a)
    O = [[10, 20], [10, 20], [11, 18], [12, 18]]; C = [[10, 20], [11, 18], [12, 18], [12, 20]]
    n = simulate(mkm(O, C), {1: (A(0, 1), A(.5, .5))}, 0, 3, 0, 0)
    ok('等權無成本手算', np.allclose(n, [1, .5 * 1.1 + .5 * .9, .5 * 1.2 + .5 * .9, .5 * 1.2 + .5 * 1.0]))
    # 2) 再平衡：第 2 日開盤 A=11、B=18 → 權益 0.55+0.45=1.0，調回各 0.5
    n = simulate(mkm(O, C), {1: (A(0, 1), A(.5, .5)), 2: (A(0, 1), A(.5, .5))}, 0, 3, 0, 0)
    ok('再平衡手算', np.allclose(n[2:], [.5 / 11 * 12 + .5, .5 / 11 * 12 + .5 / 18 * 20]))
    # 3) 成本：滿倉時買單縮小到現金用完
    n = simulate(mkm([[10], [10]], [[10], [10]]), {1: (A(0), A(1.0))}, 0, 1, .01, .02)
    ok('滿倉含成本縮單', np.isclose(n[1], 1 / 1.01))
    # 4) 漲停鎖死隔日補買、跌停鎖死隔日補賣，資金回來後補足差額
    O = [[10, 10], [10, 10], [10, 10], [5, 10], [5, 10]]; C = O
    m = mkm(O, C, ldl=[[0, 0], [0, 0], [1, 0], [0, 0], [0, 0]])
    lg = []; n = simulate(m, {1: (A(0), A(1.0)), 2: (A(1), A(1.0))}, 0, 4, 0, 0, lg)
    ok('跌停鎖死 → 隔日賣、隔日補買', np.allclose(n, [1, 1, 1, .5, .5]) and [(x[0], x[1], x[2]) for x in lg if x[1] >= 0] == [(1, 0, 'BUY'), (3, 0, 'SELL'), (3, 1, 'BUY')])
    m = mkm(O, C, lul=[[0, 0], [1, 0], [0, 0], [0, 0], [0, 0]])
    lg = []; simulate(m, {1: (A(0), A(1.0))}, 0, 4, 0, 0, lg)
    ok('漲停鎖死 → 隔日買', [(x[0], x[2]) for x in lg if x[1] >= 0] == [(2, 'BUY')])
    # 5) 下市出清
    m = mkm([[10], [10], [9], [9]], [[10], [10], [8], [1]], valid=[[1], [1], [1], [0]], last=[2])
    n = simulate(m, {1: (A(0), A(1.0))}, 0, 3, 0, .01)
    ok('下市以最後有效日收盤出清', np.allclose(n, [1, 1, .8, .8 * .99]))
    # 6) 真實資料：現金守恆＋以帳本獨立重算淨值
    mk, S, mi, dates = load_market(); rng = np.random.default_rng(1)
    for v in ('all_base', 'all_main'):
        tg = make_targets(S, mi, v, rng_path(0, 0))[0]
        d0 = int((dates < START).sum()); lg = []
        nav = simulate(mk, tg, d0, len(dates) - 1, log=lg)
        chk = replay(mk, lg, d0, len(dates) - 1)
        ok(f'{v} 帳本重放淨值一致（最大相對差 {np.max(np.abs(chk / nav - 1)):.1e}，成交 {sum(x[1] >= 0 for x in lg)} 筆）', np.allclose(chk, nav, rtol=1e-9))
        b = sum(x[2] == 'BUY' for x in lg); s = sum(x[2] == 'SELL' for x in lg); dl = [x for x in lg if x[2] == 'DELIST']
        print('   買', b, '賣', s, '下市出清', len(dl), [(str(dates[x[0]].date()), mi['keys'][x[1]]) for x in dl][:8])
        bad = [x for x in lg if x[2] == 'BUY' and not mk.canbuy[x[0], x[1]]] + [x for x in lg if x[2] == 'SELL' and not mk.cansell[x[0], x[1]]]
        ok('   無違規成交', not bad)
    # 7) 抽查名單與成交
    tgB, tgM = (make_targets(S, mi, v, rng_path(0, 0))[0] for v in ('all_base', 'all_main'))
    LB, LM = (build_lists(S, mi['sid'], 'all', im, .5) for im in (False, True))
    for k in (100, 200):
        t = S['rb'][k]; print('換股日', dates[t].date(), 'U', S['U'][k].sum(), '現行', len(LB[k]), '改良', len(LM[k]))
        ix = LB[k]; r, p = pct_rank(S['R5'][k][ix]), pct_rank(S['PUB'][k][ix])
        wB, wM = dict(zip(*tgB[t + 1])), dict(zip(*tgM[t + 1]))
        for q, j in enumerate(ix):
            print(f"   {mi['keys'][j]:>7} R4 {S['R4'][k][j]:+.3f} WR {S['WR'][k][j]:5.1f} DH {S['DH'][k][j]:+.3f} R5 {S['R5'][k][j]:+.2f} p{r[q]:.2f} PUB {S['PUB'][k][j]:+.3f} p{p[q]:.2f} ATR {S['ATRP'][k][j]:.4f} {'留' if j in LM[k] else '剔'} w現 {wB.get(j, 0):.4f} w改 {wM.get(j, 0):.4f}")


def replay(mk, lg, d0, d1):
    """只用成交紀錄獨立重算淨值：現金由成交金額累加，持股由成交單位累加。"""
    T, N = mk.Cff.shape; du = {}; dc = np.zeros(d1 - d0 + 1); dc[0] = 1.0
    for d, j, a, q, px in lg:
        if a == 'REBAL': continue
        if a == 'BUY': dc[d - d0] -= q * px * (1 + BUYC); du.setdefault(j, []).append((d, q))
        else: dc[d - d0] += q * px * (1 - SELLC); du.setdefault(j, []).append((d, -q))
    v = np.cumsum(dc)
    for j, ev in du.items():
        x = np.zeros(d1 - d0 + 1)
        for d, q in ev: x[d - d0] += q
        x = np.cumsum(x); p = mk.Cff[d0:d1 + 1, j]
        v += np.where(np.abs(x) > 1e-14, x * np.nan_to_num(p), 0)
    return v


# ───────────────────────── 主程式 ─────────────────────────
def load_market():
    r = lambda n: np.load(OUT / f'{n}.npy', mmap_mode='r')
    m = np.load(OUT / 'misc.npz'); mi = {k: m[k] for k in m.files}
    s = np.load(OUT / 'signals.npz'); S = {k: s[k] for k in s.files}
    mk = Market(r('O'), r('C'), r('Cff'), r('cansell'), r('canbuy'), mi['last_valid'])
    return mk, S, mi, pd.DatetimeIndex(mi['dates'])


def rng_path(seed, p): return np.random.default_rng([309, seed, p])


def make_targets(S, mi, ver, rng, lists=None):
    """各版本共用同一組略過亂數（對全部股票抽籤），版本間差異不含抽籤雜訊。"""
    pool, imp, c, x = VERSIONS[ver]; M = 10 if pool == 'all' else 5
    lists = lists or build_lists(S, mi['sid'], pool, imp, c)
    N = len(mi['sid']); tg = {}; info = []
    for k, t in enumerate(S['rb']):
        keep = rng.random(N) >= SKIP
        ix = lists[k]; ix = ix[keep[ix]]
        w = weights(ix, S['ATRP'][k][ix], imp, x, M)
        tg[int(t) + 1] = (ix, w); info.append((len(ix), w.sum(), w.max() if len(w) else 0.0))
    return tg, np.array(info)


def run(ver):
    f = OUT / f'nav_{ver}.npz'
    if f.exists(): print(ver, '已存在，略過'); return
    mk, S, mi, dates = load_market(); t0 = time.time()
    for k in ('O', 'C', 'Cff', 'cansell', 'canbuy'): setattr(mk, k, np.asarray(getattr(mk, k)))
    pool, imp, c, x = VERSIONS[ver]
    lists = build_lists(S, mi['sid'], pool, imp, c)
    d00 = int((dates < START).sum()); d1 = len(dates) - 1
    NAV = np.ones((300, d1 - d00 + 1)); INFO = np.empty((300, len(S['rb']), 3)); off = np.empty(300, int)
    i = 0
    for seed in (0, 1, 2):
        for p in range(100):
            tg, info = make_targets(S, mi, ver, rng_path(seed, p), lists)
            s = d00 + p % 20
            tg = {d: v for d, v in tg.items() if d - 1 >= s and d <= d1}
            NAV[i, s - d00:] = simulate(mk, tg, s, d1); INFO[i] = info; off[i] = p % 20; i += 1
        print(ver, 'seed', seed, f'{time.time() - t0:.0f}s', flush=True)
    np.savez(f, nav=NAV, info=INFO, off=off, dates=dates[d00:].values, nlist=np.array([len(a) for a in lists]))


SEG = {'全期': ('2005-01-01', '2024-12-31'), '2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24': ('2021-01-01', '2024-12-31')}


def metrics(ver):
    z = np.load(OUT / f'nav_{ver}.npz'); nav, off = z['nav'], z['off']; dates = pd.DatetimeIndex(z['dates'])
    ret = np.diff(np.concatenate([np.ones((300, 1)), nav], 1), axis=1) / np.concatenate([np.ones((300, 1)), nav[:, :-1]], 1)
    out = {}
    for s, (a, b) in SEG.items():
        m = (dates >= a) & (dates <= b); r = ret[:, m]; first = m.argmax()
        ar, dd = np.empty(300), np.empty(300)
        for i in range(300):
            x = r[i, max(0, off[i] - first):] if first == 0 else r[i]     # 起點錯開：天數由該路徑起始日算
            v = np.cumprod(1 + x); ar[i] = v[-1] ** (252 / len(x)) - 1
            dd[i] = (v / np.maximum(1.0, np.maximum.accumulate(v)) - 1).min()
        out[s] = dict(ann=ar, mdd=dd, cal=ar / np.abs(dd))
    pm = dates.to_period('M'); e = np.flatnonzero(np.append(pm[1:] != pm[:-1], True))
    mv = np.concatenate([np.ones((300, 1)), nav[:, e]], 1); mr = mv[:, 1:] / mv[:, :-1] - 1
    assert mr.shape[1] == 240
    out['w5'] = np.sort(mr, 1)[:, :12].mean(1)
    out['info'] = z['info']; out['nlist'] = z['nlist']
    return out


def report():
    R = {v: metrics(v) for v in VERSIONS}
    med = lambda x: float(np.median(x)); L = []
    L += ['| 版本 | 分段 | 年化 | 最大回撤 | Calmar |', '|---|---|---|---|---|']
    J = {}
    for v, r in R.items():
        J[v] = {s: {k: med(r[s][k]) for k in ('ann', 'mdd', 'cal')} for s in SEG}; J[v]['w5'] = med(r['w5'])
        J[v]['seedcal'] = [med(r['全期']['cal'][i * 100:(i + 1) * 100]) for i in range(3)]
        for s in SEG:
            a = J[v][s]; L.append(f"| {v} | {s} | {a['ann']:+.2%} | {a['mdd']:.2%} | {a['cal']:.3f} |")
    L += ['', '| 版本 | 最差 5% 月平均 | 略過前平均檔數 | 平均檔數 | 平均總權重 | 平均最大單檔權重 | 全期 Calmar（3 組種子） |', '|---|---|---|---|---|---|---|']
    for v, r in R.items():
        i = r['info'].reshape(-1, 3); J[v]['info'] = i.mean(0).tolist(); J[v]['nlist'] = float(r['nlist'].mean())
        L.append(f"| {v} | {J[v]['w5']:.2%} | {J[v]['nlist']:.2f} | {i[:, 0].mean():.2f} | {i[:, 1].mean():.3f} | {i[:, 2].mean():.3f} | {' / '.join(f'{x:.3f}' for x in J[v]['seedcal'])} |")
    d = lambda a, b, s: J[a][s]['cal'] - J[b][s]['cal']
    L += ['', '| 判準 | 對象 | 數值 | 結果 |', '|---|---|---|---|']; P = []
    def crit(n, o, val, c): P.append(bool(c)); L.append(f"| {n} | {o} | {val} | {'通過' if c else '不通過'} |")
    for pl in ('all', 'even'):
        a, b = f'{pl}_main', f'{pl}_base'; nm = '全部' if pl == 'all' else '偶數'
        crit('1 全期 Calmar 差 ≥ +0.15', nm, f"{d(a, b, '全期'):+.3f}", d(a, b, '全期') >= .15)
        dd = [d(a, b, s) for s in list(SEG)[1:]]
        crit('2 各段 Calmar 差 > −0.05', nm, ' / '.join(f'{x:+.3f}' for x in dd), min(dd) > -.05)
        crit('3 最差 5% 月不低於現行', nm, f"{J[a]['w5']:.3%} vs {J[b]['w5']:.3%}", J[a]['w5'] >= J[b]['w5'])
    nb = {v: d(v, 'all_base', '全期') for v in ('all_c40', 'all_c60', 'all_x20', 'all_x30')}
    crit('4 四鄰居全期 Calmar 差 ≥ 0', '全部', ' / '.join(f'{k[4:]} {x:+.3f}' for k, x in nb.items()), min(nb.values()) >= 0)
    json.dump(J, open(OUT / 'phase1.json', 'w'), ensure_ascii=False, indent=1)
    print('\n'.join(L)); return L


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'factors': factors()
    elif a[0] == 'test': test()
    elif a[0] == 'run': [run(v) for v in a[1:]]
    elif a[0] == 'report': report()
