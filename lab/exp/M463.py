# M-463：台指期獨立交易 第 0 步——TX 連續合約與四條基準線（登記見 registry_M.md M-463）
# 資料：tw-data v1.1.1 的 staged/TaiwanFuturesDaily 等；路徑依 lab/config.toml [data].twdata，
#       找不到時用環境變數 TWD_FUT（雲端沙箱只取期貨與指數子集時用）。載入即截到 2024-11-24。
import os, sys, glob, tomllib
from pathlib import Path
import numpy as np, pandas as pd

LAB = Path(__file__).resolve().parents[1]; ROOT = LAB.parent
CUT = pd.Timestamp('2024-11-24')
SEGS = {'探索 2007–15': ('2007-01-01', '2015-12-31'), '確認 2016–24/11': ('2016-01-01', '2024-11-24'),
        '2016–20': ('2016-01-01', '2020-12-31'), '2021–24/11': ('2021-01-01', '2024-11-24')}
FEE, PT, MULT = 8.0, 1.0, 10.0           # 微台指：手續費 8 元／邊（使用者 2026-12-06 提供：經手費 4.8＋結算 3.2）、滑價 1 點、每點 10 元
TAX = 2e-5


def twd():
    c = tomllib.load(open(LAB / 'config.toml', 'rb'))['data']
    p = (ROOT / c['twdata']).resolve()
    if (p / 'staged' / 'TaiwanFuturesDaily').exists(): return p
    q = os.environ.get('TWD_FUT')
    if q and (Path(q) / 'staged' / 'TaiwanFuturesDaily').exists(): return Path(q)
    sys.exit('找不到 tw-data（config twdata 或 TWD_FUT）')


def load():
    D = twd()
    f = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(D / 'staged/TaiwanFuturesDaily/*.parquet')))])
    f = f[(f.futures_id == 'TX') & (f.trading_session == 'position') & f.contract_date.str.fullmatch(r'\d{6}')].copy()
    f['date'] = pd.to_datetime(f.date); f = f[f.date <= CUT]
    s = pd.read_parquet(D / 'staged/TaiwanFuturesFinalSettlementPrice/all.parquet')
    s = s[(s.futures_id == 'TX') & s.contract_month.str.fullmatch(r'\d{6}')]
    exp = pd.Series(pd.to_datetime(s.date).values, index=s.contract_month.astype(str)).sort_index()
    ix = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(D / 'staged/TaiwanStockPrice_index/*.parquet')))])
    ix = ix[ix.stock_id == 'TAIEX'].copy(); ix['date'] = pd.to_datetime(ix.date)
    for a, b in (('max', 'high'), ('min', 'low')):          # 整理層欄名隨年份不同（舊檔 max/min、新檔 high/low）
        if b in ix: ix[a] = ix[a].fillna(ix[b]) if a in ix else ix[b]
    assert ix['max'].notna().all() and ix['min'].notna().all(), '指數高低點有缺值'
    ix = ix[ix.date <= CUT].drop_duplicates('date').set_index('date').sort_index()[['open', 'max', 'min', 'close']]
    tr = pd.read_parquet(D / 'staged/TaiwanStockTotalReturnIndex/all.parquet')
    tr = tr[tr.stock_id == 'TAIEX'].copy(); tr['date'] = pd.to_datetime(tr.date)
    tr = tr[tr.date <= CUT].drop_duplicates('date').set_index('date')['price'].sort_index()
    return f, exp, ix, tr


def continuous(f, exp):
    """每日持有合約：最近月且「今天 < 該合約結算日前一個交易日」者；結算日前一交易日收盤換月。"""
    days = pd.DatetimeIndex(sorted(f.date.unique()))
    O = f.pivot_table(index='date', columns='contract_date', values='open', aggfunc='first').reindex(days)
    C = f.pivot_table(index='date', columns='contract_date', values='close', aggfunc='first').reindex(days)
    O = O.where(O > 0); C = C.where(C > 0)
    months = sorted(exp.index)
    roll_day = {}                                  # 合約 → 換出日（結算日前一個交易日）
    for m in months:
        e = exp[m]; k = days.searchsorted(e)       # 結算日在 days 中的位置
        if 0 < k <= len(days): roll_day[m] = days[k - 1]
    held = []
    mi = 0
    for d in days:                                 # 收盤後持有的合約
        while mi < len(months) and (months[mi] not in roll_day or roll_day[months[mi]] <= d): mi += 1
        held.append(months[mi] if mi < len(months) else None)
    held = pd.Series(held, index=days)
    prev_held = held.shift(1)
    # 第 t 日用「t−1 收盤後持有的合約」計算：前收、開、收
    def pick(M, h): return np.array([M.at[d, c] if (c is not None and c in M.columns) else np.nan for d, c in zip(M.index, h)])
    cprev = pd.Series(pick(C.shift(1), prev_held), index=days)
    o = pd.Series(pick(O, prev_held), index=days); c = pd.Series(pick(C, prev_held), index=days)
    roll = (held != prev_held) & prev_held.notna()
    df = pd.DataFrame({'held': prev_held, 'cprev': cprev, 'o': o, 'c': c, 'roll_close': roll})
    return df.iloc[1:]


def bull_line(hi, lo, dates):
    """多空點：上月第一個交易日到當日的最高＋最低中點；回傳中點陣列。"""
    m = dates.to_period('M'); first = pd.Series(np.arange(len(dates)), index=dates).groupby(m).min()
    mi = {p: i for i, p in enumerate(first.index)}; out = np.full(len(dates), np.nan)
    for t in range(len(dates)):
        k = mi[m[t]]; a = first.iloc[k - 1] if k > 0 else first.iloc[0]
        out[t] = (hi[a:t + 1].max() + lo[a:t + 1].min()) / 2
    return out


def simulate(sig, cf, mult=1.0):
    """sig：t 日收盤決定的目標部位（+1／−1／0，index＝日期）；t+1 開盤成交。回傳日報酬與明細。"""
    tgt = sig.reindex(cf.index).ffill().fillna(0.0)
    new = tgt.shift(1).fillna(0.0)                         # 今天開盤要換成的部位
    old = new.shift(1).fillna(0.0)
    cp, o, c = cf.cprev, cf.o.fillna(cf.cprev), cf.c.fillna(cf.o.fillna(cf.cprev))
    gross = (old * (o - cp) + new * (c - o)) / cp
    per_side = (FEE / MULT + PT) / cp + TAX                # 一口每邊成本占名目
    trade = (new - old).abs() * per_side.values
    rollc = cf.roll_close.astype(float) * new.abs() * 2 * per_side   # 換月：收盤平舊、建新
    cost = (trade + rollc) * mult
    r = (gross - cost).fillna(0.0)
    return r, gross.fillna(0.0), cost.fillna(0.0), new


def met(r):
    r = r.dropna()
    if len(r) < 20: return dict(ann=np.nan, mdd=np.nan, cal=np.nan, sh=np.nan)
    eq = (1 + r).cumprod(); yrs = len(r) / 252; ann = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = (eq / eq.cummax() - 1).min(); sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    return dict(ann=ann, mdd=mdd, cal=ann / -mdd if mdd < 0 else np.nan, sh=sh)


def segs_of(pos):
    """部位序列 → [(值, 長度)]"""
    v = pos.to_numpy(); out = []; s = 0
    for t in range(1, len(v) + 1):
        if t == len(v) or v[t] != v[s]: out.append((v[s], t - s)); s = t
    return out


def main():
    f, exp, ix, tr = load()
    cf = continuous(f, exp)
    d = cf.index
    L = ['# M-463：TX 連續合約與基準線（tw-data v1.1.1；截至 2024-11-24；t 日收盤訊號、t+1 開盤成交；微台指成本）\n']

    # ── 資料檢查
    bad = cf[['cprev', 'o', 'c']].isna().any(axis=1)
    trr = tr.pct_change().reindex(d)
    r1, g1, c1, _ = simulate(pd.Series(1.0, index=d), cf)
    L.append('## 1. 連續合約資料檢查\n')
    L.append(f'- 期間 {d[0].date()}～{d[-1].date()}，{len(d)} 個交易日；換月 {int(cf.roll_close.sum())} 次；價格缺值（開或收為空，以前值補）{int(bad.sum())} 日'
             f'（其中只缺開盤 {int((cf.o.isna() & cf.c.notna()).sum())}、缺收盤 {int(cf.c.isna().sum())}）。')
    L.append('| 區段 | 連續合約做多（未扣成本）年化 | 報酬指數年化 | 差 | 日報酬相關 |\n|---|---|---|---|---|')
    for k, (a, b) in SEGS.items():
        x = g1.loc[a:b]; y = trr.loc[a:b]; ok = x.notna() & y.notna()
        ma, mb = met(x)['ann'], met(y.fillna(0))['ann']
        L.append(f'| {k} | {ma:+.1%} | {mb:+.1%} | {(ma - mb) * 100:+.1f} 點 | {np.corrcoef(x[ok], y[ok])[0, 1]:.3f} |')
    big = (g1 - trr).abs().sort_values(ascending=False).head(5)
    L.append('- 期貨與報酬指數日報酬差最大的 5 天（檢查換月是否乾淨）：' + '、'.join(f'{t.date()}（{g1[t]:+.1%} vs {trr[t]:+.1%}{"，換月" if cf.roll_close.shift(-1).get(t, False) or cf.roll_close.get(t, False) else ""}）' for t in big.index))

    # ── 訊號（加權價格指數，t 日收盤可得）
    px = ix.close.reindex(d).ffill(); hi = ix['max'].reindex(d).ffill(); lo = ix['min'].reindex(d).ffill()
    # 200 日線與多空點需暖機：用全部指數歷史計算再對齊
    allx = ix.copy(); ad = allx.index
    line_hl = pd.Series(bull_line(allx['max'].to_numpy(), allx['min'].to_numpy(), ad), index=ad)
    line_c = pd.Series(bull_line(allx.close.to_numpy(), allx.close.to_numpy(), ad), index=ad)
    ma200 = allx.close.rolling(200).mean()
    S = {
        'B1 一直做多': pd.Series(1.0, index=ad),
        'B2 多空點多空（盤中高低，主版）': pd.Series(np.where(allx.close >= line_hl, 1.0, -1.0), index=ad),
        'B2c 多空點多空（收盤版，L-155 程式）': pd.Series(np.where(allx.close >= line_c, 1.0, -1.0), index=ad),
        'B3 200 日線多空': pd.Series(np.where(ma200.isna(), 0.0, np.where(allx.close >= ma200, 1.0, -1.0)), index=ad),
        'B2L 多空點只做多（盤中高低）': pd.Series(np.where(allx.close >= line_hl, 1.0, 0.0), index=ad),
        'B3L 200 日線只做多': pd.Series(np.where(ma200.isna(), 0.0, np.where(allx.close >= ma200, 1.0, 0.0)), index=ad),
    }
    R = {}; P = {}; COST = {}; G = {}
    for k, s in S.items():
        r, g, c, pos = simulate(s, cf); R[k], G[k], COST[k], P[k] = r, g, c, pos
    R2 = {k: simulate(s, cf, mult=2.0)[0] for k, s in S.items()}

    L.append('\n## 2. 基準線（扣成本；1 倍名目）\n')
    for seg, (a, b) in SEGS.items():
        L.append(f'### {seg}\n')
        L.append('| 基準線 | 年化 | 最大回撤 | Calmar | Sharpe | 多／空時間 | 每年交易次數 | 每年成本 | 多單累計／空單累計（未扣成本，加總） | 成本×2 年化／Calmar |\n|---|---|---|---|---|---|---|---|---|---|')
        for k in S:
            r = R[k].loc[a:b]; m = met(r); pos = P[k].loc[a:b]; g = G[k].loc[a:b]; yrs = len(r) / 252
            ntr = (pos.diff().abs() > 0).sum() / yrs
            lg = g[pos > 0].sum(); sg = g[pos < 0].sum(); m2 = met(R2[k].loc[a:b])
            L.append(f'| {k} | {m["ann"]:+.1%} | {m["mdd"]:.1%} | {m["cal"]:.2f} | {m["sh"]:.2f} | {(pos > 0).mean():.0%}／{(pos < 0).mean():.0%} | {ntr:.1f} | {COST[k].loc[a:b].sum() / yrs:.2%} | {lg:+.0%}／{sg:+.0%} | {m2["ann"]:+.1%}／{m2["cal"]:.2f} |')
        L.append('')

    # ── B4 隨機（段落順序打亂）
    L.append('## 3. B4 隨機進出（多空段落順序打亂，段長、多空比例、交易次數不變；1,000 次）\n')
    L.append('| 對象 | 區段 | 實際年化 | 隨機年化 中位數［5%，95%］ | 年化百分位 | 實際 Calmar | 隨機 Calmar 中位數［5%，95%］ | Calmar 百分位 |\n|---|---|---|---|---|---|---|---|')
    rng = np.random.default_rng(463)
    for k in ('B2 多空點多空（盤中高低，主版）', 'B3 200 日線多空'):
        for seg, (a, b) in list(SEGS.items())[:2]:
            sig = S[k].loc[a:b]
            sg = segs_of(sig); A, C = [], []
            for _ in range(1000):
                order = rng.permutation(len(sg)); v = np.concatenate([np.full(sg[i][1], sg[i][0]) for i in order])
                r = simulate(pd.Series(v, index=sig.index), cf.loc[a:b])[0]; m = met(r); A.append(m['ann']); C.append(m['cal'])
            A, C = np.array(A), np.array(C); m = met(R[k].loc[a:b])
            pa = (A < m['ann']).mean() * 100; pc = (C < m['cal']).mean() * 100
            L.append(f'| {k} | {seg} | {m["ann"]:+.1%} | {np.median(A):+.1%}［{np.percentile(A, 5):+.1%}，{np.percentile(A, 95):+.1%}］ | {pa:.0f} | {m["cal"]:.2f} | {np.median(C):.2f}［{np.percentile(C, 5):.2f}，{np.percentile(C, 95):.2f}］ | {pc:.0f} |')

    # ── 與 X1、定版合併版的相關
    def ser(key, name):
        z = np.load(LAB / 'results' / key / 'series.npz', allow_pickle=True)
        i = list(map(str, z['names'])).index(name); dd = pd.DatetimeIndex(z['dates'].astype('datetime64[D]'))
        v = z['values']; v = v[:, i] if v.ndim == 2 and v.shape[0] == len(dd) else v[i]
        return pd.Series(v, index=dd)
    ext = {}
    for key, name, lab in (('M294', 'x_dh5_det', 'X1 主候選 x_dh5'), ('L163', 'merge_A', '定版合併版 T2＋T1')):
        try: ext[lab] = ser(key, name)
        except Exception as e: L.append(f'- 讀不到 {key} {name}：{e}')
    L.append('\n## 4. 與既有策略的報酬相關（2007-01～2024-11-24）\n')
    L.append('| 基準線 | ' + ' | '.join(f'{x} 日／月' for x in ext) + ' |\n|' + '---|' * (1 + len(ext)))
    for k in S:
        cells = []
        for x, s in ext.items():
            a = R[k].loc['2007-01-01':'2024-11-24']; b = s.reindex(a.index); ok = b.notna()
            am = (1 + a[ok]).groupby(a[ok].index.to_period('M')).prod() - 1; bm = (1 + b[ok]).groupby(b[ok].index.to_period('M')).prod() - 1
            cells.append(f'{np.corrcoef(a[ok], b[ok])[0, 1]:.2f}／{np.corrcoef(am, bm)[0, 1]:.2f}')
        L.append(f'| {k} | ' + ' | '.join(cells) + ' |')

    # ── 逐年（探索＋確認）
    L.append('\n## 5. 逐年報酬（扣成本）\n')
    ks = list(S)[:4]
    L.append('| 年 | ' + ' | '.join(ks) + ' |\n|' + '---|' * (1 + len(ks)))
    for y in range(2007, 2025):
        L.append(f'| {y} | ' + ' | '.join(f'{(1 + R[k].loc[str(y)]).prod() - 1:+.1%}' for k in ks) + ' |')

    head = (f'B1 做多 探索/確認 Calmar {met(R["B1 一直做多"].loc["2007":"2015"])["cal"]:.2f}/{met(R["B1 一直做多"].loc["2016":"2024-11-24"])["cal"]:.2f}；'
            f'B2 {met(R["B2 多空點多空（盤中高低，主版）"].loc["2007":"2015"])["cal"]:.2f}/{met(R["B2 多空點多空（盤中高低，主版）"].loc["2016":"2024-11-24"])["cal"]:.2f}；'
            f'B3 {met(R["B3 200 日線多空"].loc["2007":"2015"])["cal"]:.2f}/{met(R["B3 200 日線多空"].loc["2016":"2024-11-24"])["cal"]:.2f}')
    series = {k: R[k].loc['2007-01-01':] for k in S}
    return dict(summary='\n'.join(L), headline=head, series=series, n_variants=0)


if __name__ == '__main__':
    out = main(); print(out['summary'])
