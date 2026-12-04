# 每月全部換股型（kind: monthly_full）：X 線（L-165／L-171 E1／L-182）。
# 每月換股日 t（日期 > rebalance.day 的第一個交易日）收盤決定名單，t+1 開盤調整到目標權重 1／max(n, min_n)，不足留現金。
# 執行規則＝L-171 E1：漲停鎖死／開盤可疑／停牌／無開盤價不買，之後每日開盤重試到下次換股；跌停鎖死／停牌不賣，次日重試；
# 開盤可疑日以收盤價賣；下市（最後有效日之後）以最後有效日收盤出清（主版本 A）。
# 回測（FullSim.path）與模擬交易（live.py 的 FullBook）共用同一個 Account.step，保證一致。
# 驗收：lab/kit/test_kit_full.py（逐筆等於 lab/exp/L171.XFix 與 L184.XD）。
import numpy as np, pandas as pd
from data import Base

KNOWN = {'name', 'note', 'kind', 'start', 'universe', 'rebalance', 'pool', 'filters', 'weight', 'portfolio', 'execution', 'costs', 'paths'}


def check_spec(S):
    bad = set(S) - KNOWN
    if bad: raise ValueError(f'monthly_full 設定檔有不認得的欄位：{sorted(bad)}')
    if S['execution'] != 'E1': raise ValueError('monthly_full 只支援 execution＝E1')
    if S['weight']['kind'] != 'equal_min_n': raise ValueError(f"未支援的 weight：{S['weight']['kind']}")


class FullSim:
    def __init__(self, S, B=None):
        check_spec(S); self.S = S; self.B = B or Base(); B = self.B
        self.dates = B.dates; self.T = len(self.dates); self.N = B.N
        self.U = np.asarray(B.get(S['universe']), bool); self.V = np.asarray(B.get('VALID'), bool)
        self.OA = np.asarray(B.get('OA'), np.float64); self.Cf = np.nan_to_num(np.asarray(B.get('CAff'), np.float64))
        self.CA = np.asarray(B.get('CA'), np.float64); self.LASTV = np.asarray(B.get('LASTV'))
        self.LU = np.asarray(B.get('LUL'), bool); self.LD = np.asarray(B.get('LDL'), bool); self.OS = np.asarray(B.get('OSUS'), bool)
        c = S['costs']; self.FEE, self.TAX, self.SLIP = c['fee'], c['tax'], c['slip']
        self.SKIP = S['portfolio'].get('skip_prob', 0.0); self.MINN = S['weight']['min_n']
        d = self.dates; ds = pd.Series(d, index=d); s = ds[ds.dt.day > S['rebalance']['day']]
        self.rd = [d.get_loc(x) for x in s.groupby(s.dt.to_period('M')).min() if x >= pd.Timestamp(S.get('start', '2004-12-01'))]
        self.RD = set(self.rd)
        P = S['pool']; self.PF = np.asarray(B.get(P['factor']), np.float64)
        self.FF = [(f, np.asarray(B.get(f['factor']), np.float64)) for f in S.get('filters', [])]
        self._lists = {}

    def pool(self, t):
        P = self.S['pool']; r = self.PF[t]; jj = np.nonzero(self.U[t] & np.isfinite(r))[0]
        if len(jj) <= P.get('min_universe', 50): return np.array([], int)
        q = np.quantile(r[jj], 1 - P['top_pct']); return jj[r[jj] >= q]

    def lists(self, t):
        """第 t 日收盤的名單（由小到大的股票欄位號）。"""
        if t not in self._lists:
            c = self.pool(t)
            for f, A in self.FF:
                v = A[t, c]
                if f['kind'] == 'lt': c = c[np.isfinite(v) & (v < f['value'])]
                elif f['kind'] == 'ge': c = c[np.isfinite(v) & (v >= f['value'])]
                else: raise ValueError(f"未支援的 filter：{f['kind']}")
            self._lists[t] = c
        return self._lists[t]

    def path(self, p=0, seed_base=1000, start=None, end=None, skip=None, offset=True):
        """第 p 條擾動路徑：起始日錯開 p mod 20（offset=False 不錯開）、每次換股每檔以 skip_prob 機率略過。"""
        i0 = int(self.dates.searchsorted(pd.Timestamp(start or self.S['start'])))
        T = self.T if end is None else int(self.dates.searchsorted(pd.Timestamp(end), side='right'))
        rng = np.random.default_rng(seed_base + p); s0 = i0 + (p % 20 if offset else 0)
        A = Account(self, 1.0, self.SKIP if skip is None else skip, rng); ret = np.zeros(T)
        for i in range(s0, T): ret[i] = A.step(i, s0)
        return pd.Series(ret[i0:T], index=self.dates[i0:T]), A

    def run(self, npaths=None, seed_base=1000, **kw):
        n = npaths or self.S.get('paths', 100)
        R = [self.path(p, seed_base, **kw)[0] for p in range(n)]
        return dict(paths=R, mean=pd.concat(R, axis=1).fillna(0).mean(axis=1))


class Account:
    """單一帳戶逐日狀態（股數、現金、待重試買賣）。step(i) 處理第 i 日：下市 → 換股或重試 → 收盤記帳，回傳日報酬。"""

    def __init__(self, sim, cash, skip, rng):
        self.sim = sim; self.sh = np.zeros(sim.N); self.cash = cash; self.eqp = cash; self.skip = skip; self.rng = rng
        self.psell = {}; self.pbuy = {}; self.log = []; self.target = None; self.override = {}
        self.cost = np.zeros(sim.N); self.real = []          # 持股成本（含手續費、滑價）、已實現損益紀錄（只記帳，不影響報酬）

    def _bpx(self, i, j):
        o = self.override.get((i, int(j), 'buy')); return o if o is not None else self.sim.OA[i, j] * (1 + self.sim.SLIP)

    def _spx(self, i, j):
        o = self.override.get((i, int(j), 'sell'))
        if o is not None: return o
        s = self.sim; return (s.CA[i, j] if (s.OS[i, j] or not s.OA[i, j] > 0) else s.OA[i, j]) * (1 - s.SLIP)

    def buyable(self, i, j): s = self.sim; return s.V[i, j] and s.OA[i, j] > 0 and not s.LU[i, j] and not s.OS[i, j]

    def sellable(self, i, j): s = self.sim; return s.V[i, j] and not s.LD[i, j] and (s.OA[i, j] > 0 or s.OS[i, j])

    def _book_sell(self, i, j, q, px, why):
        s = self.sim; got = q * px * (1 - s.FEE - s.TAX); c = self.cost[j] * (q / self.sh[j]) if self.sh[j] > 0 else 0.0
        self.cost[j] -= c; self.real.append((s.dates[i], int(j), got, c, why)); return got

    def _sell(self, i, j, q, why):
        s = self.sim; px = self._spx(i, j); self._book_sell(i, j, q, px, why); self.cash += q * px * (1 - s.FEE - s.TAX); self.sh[j] -= q
        self.log.append((s.dates[i], '賣', int(j), q, px, why))

    def _buy(self, i, j, amt, why):
        s = self.sim; a = min(amt, self.cash * (1 - s.FEE) / (1 + s.SLIP))
        if a <= 0: return
        out = a * (1 + s.SLIP) / (1 - s.FEE); o = self.override.get((i, int(j), 'buy'))
        q = a / s.OA[i, j] if o is None else out * (1 - s.FEE) / o      # 有實際成交價時，股數依實際價計算
        self.sh[j] += q; self.cash -= out; self.cost[j] += out
        self.log.append((s.dates[i], '買', int(j), q, self._bpx(i, j), why))

    def step(self, i, s0):
        s = self.sim; sh = self.sh; V, OA, Cf, LV = s.V, s.OA, s.Cf, s.LASTV
        held = sh > 0; dl = held & (i > LV)
        for j in np.nonzero(dl)[0]:
            px = Cf[LV[j], j] * (1 - s.SLIP); self._book_sell(i, j, sh[j], px, '下市'); self.cash += sh[j] * px * (1 - s.FEE - s.TAX)
            self.log.append((s.dates[i], '賣', int(j), sh[j], px, '下市（最後有效日收盤）')); sh[j] = 0; self.psell.pop(j, None); self.pbuy.pop(j, None)
        t = i - 1
        if t in s.RD and t >= s0 - 1:
            self.psell.clear(); self.pbuy.clear()
            c = s.lists(t); c = c[self.rng.random(len(c)) >= self.skip]
            n = len(c); w = np.full(n, 1.0 / max(n, s.MINN)) if n else np.zeros(0)
            held = sh > 0; pxv = np.where(V[i] & (OA[i] > 0), OA[i], Cf[t])
            eq = self.cash + float((sh[held] * pxv[held]).sum())
            tgtv = np.zeros(s.N); tgtv[c] = w * eq; self.target = (t, c, w)
            curv = sh * pxv
            for j in np.nonzero(held & (curv > tgtv + 1e-12))[0]:
                q = sh[j] - (tgtv[j] / pxv[j] if pxv[j] > 0 else 0.0); q = min(q, sh[j])
                if self.sellable(i, j): self._sell(i, j, q, '換股' if tgtv[j] == 0 else '調回目標')
                else: self.psell[j] = q
            for j in np.nonzero(tgtv > curv + 1e-12)[0]:
                amt = tgtv[j] - curv[j]
                if self.buyable(i, j): self._buy(i, j, amt, '換股' if curv[j] == 0 else '調回目標')
                else: self.pbuy[j] = amt
        else:
            for j in list(self.psell):
                if self.sellable(i, j): q = min(self.psell.pop(j), sh[j]); self._sell(i, j, q, '重試賣出')
            for j in list(self.pbuy):
                if self.buyable(i, j): self._buy(i, j, self.pbuy.pop(j), '重試買進')
        held = sh > 0
        eq = self.cash + float((sh[held] * Cf[i, held]).sum()); r = eq / self.eqp - 1; self.eqp = eq
        return r


# ---------- 模擬交易（live.py 呼叫）：同一個 Account，無隨機略過、起始日不錯開 ----------

class FullBook:
    def __init__(self, sim, start, cash=1.0):
        self.sim = sim; self.i_start = int(sim.dates.searchsorted(pd.Timestamp(start)))
        self.A = Account(sim, cash, 0.0, np.random.default_rng(0)); self.equity = {}

    def run_to(self, i_end):
        self.nav = {}
        for i in range(self.i_start, i_end + 1):
            self.equity[self.sim.dates[i]] = self.A.step(i, self.i_start); self.nav[self.sim.dates[i]] = self.A.eqp


def report(bk, B, i):
    sim = bk.sim; A = bk.A; d = sim.dates[i]; sid = B.sid; Cf = sim.Cf
    name = B.P['meta']['name'].astype(str).to_numpy() if 'name' in B.P['meta'] else sid
    held = np.nonzero(A.sh > 0)[0]; mv = A.sh[held] * Cf[i, held]; eq = A.cash + mv.sum()
    L = [f"# {sim.S['name']} 每日報告 {d:%Y-%m-%d}\n", f'**帳戶**：權益 {eq:,.0f}，現金 {A.cash:,.0f}（{A.cash / eq:.0%}），持股 {len(held)} 檔\n']
    nxt = [r for r in sim.rd if r > i]
    if i in sim.RD:
        c = sim.lists(i); n = len(c); w = 1.0 / max(n, sim.MINN) if n else 0.0
        L.append(f'## 今天是換股日：明天開盤換股\n')
        L.append(f'新名單 {n} 檔，每檔目標 {w:.1%}（約 {w * eq:,.0f} 元，以今天收盤估）；' + ('不足 10 檔，其餘留現金。' if n < sim.MINN else '') + '\n')
        L += ['| 代碼 | 名稱 | 動作 | 目前市值 | 目標金額 | 約股數（今天收盤價） |', '|---|---|---|---|---|---|']
        cur = {int(j): v for j, v in zip(held, mv)}
        for j in sorted(set(cur) | set(int(x) for x in c), key=lambda j: sid[j]):
            tg = w * eq if j in set(int(x) for x in c) else 0.0; cv = cur.get(j, 0.0)
            act = '賣出' if tg == 0 else ('買進' if cv == 0 else ('加碼' if tg > cv * 1.0001 else ('減碼' if tg < cv * 0.9999 else '不動')))
            L.append(f'| {sid[j]} | {name[j]} | {act} | {cv:,.0f} | {tg:,.0f} | {tg / Cf[i, j]:,.0f} |' if Cf[i, j] > 0 else f'| {sid[j]} | {name[j]} | {act} | {cv:,.0f} | {tg:,.0f} | — |')
        L.append('\n規則：開盤一字漲停或停牌買不到，之後每天開盤再試，直到下次換股；一字跌停或停牌賣不掉，隔天再試。\n')
    else:
        if A.pbuy or A.psell:
            L.append('## 明天開盤要重試的單\n')
            for j, q in A.psell.items(): L.append(f'- 賣 {sid[j]} {name[j]}：{q:,.0f} 股')
            for j, a in A.pbuy.items(): L.append(f'- 買 {sid[j]} {name[j]}：約 {a:,.0f} 元')
            L.append('')
        if nxt: L.append(f'下次換股日：{sim.dates[nxt[0]]:%Y-%m-%d} 收盤後產生名單（隔天開盤執行）。\n')
    L += ['## 持股', '| 代碼 | 名稱 | 股數 | 收盤 | 市值 | 占權益 |', '|---|---|---|---|---|---|']
    for j, v in sorted(zip(held, mv), key=lambda x: -x[1]): L.append(f'| {sid[j]} | {name[j]} | {A.sh[j]:,.0f} | {Cf[i, j]:,.2f} | {v:,.0f} | {v / eq:.1%} |')
    return '\n'.join(L) + '\n'


def live(book_dir, cfg, B, S, overrides):
    import json
    sim = FullSim(S, B); bk = FullBook(sim, cfg['start'], cash=cfg['capital'])
    di = {d.strftime('%Y-%m-%d'): k for k, d in enumerate(sim.dates)}
    bk.A.override = {(di[a], j, sd): v for (a, j, sd), v in overrides.items() if a in di}
    i_end = B.T - 1; bk.run_to(i_end); d = sim.dates[i_end]
    (book_dir / 'reports').mkdir(exist_ok=True); rep = report(bk, B, i_end)
    (book_dir / 'reports' / f'{d:%Y-%m-%d}.md').write_text(rep, encoding='utf-8')
    pd.DataFrame(bk.A.log, columns=['日期', '買賣', 'j', '股數', '價格', '原因']).assign(代碼=lambda x: B.sid[x.j]).drop(columns='j') \
        .to_csv(book_dir / 'ledger.csv', index=False, encoding='utf-8-sig')
    pd.Series(bk.equity).to_csv(book_dir / 'daily_return.csv', header=['日報酬'], encoding='utf-8-sig')
    try: write_xlsx(bk, B, i_end, cfg, book_dir / '模擬交易.xlsx')
    except PermissionError: print('！模擬交易.xlsx 正在 Excel 開著，這次沒有更新；關掉後再跑一次即可。')
    except ImportError: print('！缺少 openpyxl：請先執行 pip install openpyxl')
    if i_end in sim.RD:
        c = sim.lists(i_end); (book_dir / 'lists').mkdir(exist_ok=True)
        pd.DataFrame({'代碼': B.sid[c]}).to_csv(book_dir / 'lists' / f'{d:%Y-%m}.csv', index=False, encoding='utf-8-sig')
    return rep


# ---------- Excel 帳本（每次執行重寫）：持股、每日權益（含圖）、月報酬、交易紀錄、說明 ----------

def write_xlsx(bk, B, i, cfg, path):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.chart import LineChart, BarChart, Reference
    sim = bk.sim; A = bk.A; sid = B.sid; d = sim.dates
    name = B.P['meta']['name'].astype(str).to_numpy() if 'name' in B.P['meta'] else sid
    Craw = np.asarray(B.P['C'], np.float64); Oraw = np.asarray(B.P['O'], np.float64)

    def af(k, j):                                   # 還原因子＝還原收盤 ÷ 未還原收盤（換算實際股數與實際價格）
        c = Craw[k, j]; a = sim.CA[k, j]
        return a / c if (c > 0 and np.isfinite(a) and a > 0) else 1.0

    F = Font(name='Arial', size=10); H = Font(name='Arial', size=10, bold=True, color='FFFFFF'); HF = PatternFill('solid', start_color='1F4E78')
    wb = Workbook()

    def sheet(ws, heads, widths):
        ws.append(heads)
        for c, w in zip(ws[1], widths):
            c.font = H; c.fill = HF; c.alignment = Alignment(horizontal='center'); ws.column_dimensions[c.column_letter].width = w
        ws.freeze_panes = 'A2'

    # 1) 持股
    ws = wb.active; ws.title = '持股'
    sheet(ws, ['代碼', '名稱', '股數', '均價', '現價', '成本', '市值', '損益', '獲利率', '占權益'], [8, 12, 10, 10, 10, 12, 12, 12, 9, 9])
    held = [j for j in np.nonzero(A.sh > 0)[0]]; held.sort(key=lambda j: -A.sh[j] * sim.Cf[i, j])
    for r, j in enumerate(held, start=2):
        f = af(i, j); shr = A.sh[j] * f; px = sim.Cf[i, j] / f
        ws.append([str(sid[j]), str(name[j]), round(shr, 2), f'=IFERROR(F{r}/C{r},0)', round(px, 2), round(A.cost[j], 0), f'=C{r}*E{r}', f'=G{r}-F{r}', f'=IFERROR(H{r}/F{r},0)', None])
    n = len(held); last = n + 1; tr = last + 2
    ws.cell(tr, 1, '現金'); ws.cell(tr, 7, round(A.cash, 0))
    ws.cell(tr + 1, 1, '權益合計'); ws.cell(tr + 1, 7, f'=SUM(G2:G{max(last, 2)})+G{tr}' if n else f'=G{tr}')
    ws.cell(tr + 1, 6, f'=SUM(F2:F{last})' if n else 0); ws.cell(tr + 1, 8, f'=SUM(H2:H{last})' if n else 0)
    ws.cell(tr + 2, 1, '期初資金'); ws.cell(tr + 2, 7, cfg['capital'])
    ws.cell(tr + 3, 1, '總報酬率'); ws.cell(tr + 3, 7, f'=G{tr + 1}/G{tr + 2}-1')
    ws.cell(tr + 4, 1, f"資料日期：{d[i]:%Y-%m-%d}；策略：{sim.S['name']}")
    for r in range(2, last + 1): ws.cell(r, 10, f'=G{r}/$G${tr + 1}')
    for row in ws.iter_rows():
        for c in row:
            c.font = H if c.row == 1 else (Font(name='Arial', size=10, bold=True) if c.row in (tr + 1, tr + 3) else F)
            if c.row == 1: continue
            if c.column in (3,): c.number_format = '#,##0'
            if c.column in (4, 5): c.number_format = '#,##0.00'
            if c.column in (6, 7, 8): c.number_format = '#,##0;[Red]-#,##0'
            if c.column in (9, 10): c.number_format = '0.0%;[Red]-0.0%'
    ws.cell(tr + 3, 7).number_format = '0.0%;[Red]-0.0%'

    # 2) 每日權益
    w2 = wb.create_sheet('每日權益'); sheet(w2, ['日期', '權益', '日報酬', '累計報酬', '高點', '回撤'], [12, 12, 9, 10, 12, 9])
    dates = list(bk.nav)
    for r, dt in enumerate(dates, start=2):
        w2.append([dt.to_pydatetime().date(), round(bk.nav[dt], 0), (f'=B{r}/B{r - 1}-1' if r > 2 else f'=B{r}/{cfg["capital"]}-1'),
                   f'=B{r}/{cfg["capital"]}-1', (f'=MAX(E{r - 1},B{r})' if r > 2 else f'=MAX({cfg["capital"]},B{r})'), f'=B{r}/E{r}-1'])
    for row in w2.iter_rows(min_row=2):
        row[0].number_format = 'yyyy-mm-dd'; row[1].number_format = '#,##0'; row[4].number_format = '#,##0'
        for c in (row[2], row[3], row[5]): c.number_format = '0.00%;[Red]-0.00%'
        for c in row: c.font = F
    if len(dates) >= 2:
        ch = LineChart(); ch.title = '累計報酬'; ch.height = 9; ch.width = 16; ch.roundedCorners = False
        ch.add_data(Reference(w2, min_col=4, min_row=1, max_row=len(dates) + 1), titles_from_data=True)
        ch.set_categories(Reference(w2, min_col=1, min_row=2, max_row=len(dates) + 1))
        ch.x_axis.number_format = 'yyyy-mm'; ch.x_axis.tickLblSkip = max(1, len(dates) // 12); ch.x_axis.tickMarkSkip = max(1, len(dates) // 12); ch.x_axis.tickLblPos = 'low'
        ch.y_axis.number_format = '0%'; ch.x_axis.delete = False; ch.y_axis.delete = False
        ch.legend = None; ch.title.overlay = False
        w2.add_chart(ch, 'H2')
        c2 = LineChart(); c2.title = '回撤'; c2.height = 7; c2.width = 16; c2.roundedCorners = False
        c2.add_data(Reference(w2, min_col=6, min_row=1, max_row=len(dates) + 1), titles_from_data=True)
        c2.set_categories(Reference(w2, min_col=1, min_row=2, max_row=len(dates) + 1))
        c2.x_axis.number_format = 'yyyy-mm'; c2.x_axis.tickLblSkip = max(1, len(dates) // 12); c2.x_axis.tickMarkSkip = max(1, len(dates) // 12); c2.x_axis.tickLblPos = 'low'
        c2.y_axis.number_format = '0%'; c2.x_axis.delete = False; c2.y_axis.delete = False
        c2.legend = None; c2.title.overlay = False
        w2.add_chart(c2, 'H21')

    # 3) 月報酬
    w3 = wb.create_sheet('月報酬'); sheet(w3, ['月份', '月底權益', '月報酬', '累計報酬'], [10, 12, 9, 10])
    ms = pd.Series(bk.nav); me = ms.groupby(ms.index.to_period('M')).last()
    for r, (m, v) in enumerate(me.items(), start=2):
        w3.append([str(m), round(v, 0), (f'=B{r}/B{r - 1}-1' if r > 2 else f'=B{r}/{cfg["capital"]}-1'), f'=B{r}/{cfg["capital"]}-1'])
    for row in w3.iter_rows(min_row=2):
        row[1].number_format = '#,##0'; row[2].number_format = '0.0%;[Red]-0.0%'; row[3].number_format = '0.0%;[Red]-0.0%'
        for c in row: c.font = F
    if len(me) >= 1:
        bc = BarChart(); bc.title = '月報酬'; bc.height = 8; bc.width = 16; bc.roundedCorners = False
        bc.add_data(Reference(w3, min_col=3, min_row=1, max_row=len(me) + 1), titles_from_data=True)
        bc.set_categories(Reference(w3, min_col=1, min_row=2, max_row=len(me) + 1))
        bc.y_axis.number_format = '0%'; bc.x_axis.tickLblPos = 'low'; bc.y_axis.tickLblPos = 'nextTo'; bc.x_axis.delete = False; bc.y_axis.delete = False; bc.legend = None; bc.title.overlay = False
        w3.add_chart(bc, 'F2')

    # 4) 交易紀錄（實際股數與實際價格；賣出列附已實現損益）
    w4 = wb.create_sheet('交易紀錄'); sheet(w4, ['日期', '代碼', '名稱', '買賣', '股數', '成交價', '金額', '已實現損益', '已實現報酬率', '原因'], [12, 8, 12, 6, 10, 10, 12, 12, 11, 18])
    di = {dt: k for k, dt in enumerate(d)}; rl = {}
    for (dt, j, got, c, why) in A.real: rl.setdefault((dt, j), []).append((got, c))
    for (dt, side, j, q, px, why) in A.log:
        k = di[dt]; f = af(k, j); r = w4.max_row + 1
        pnl = rl.get((dt, j), [None]).pop(0) if side == '賣' and rl.get((dt, j)) else None
        w4.append([dt.to_pydatetime().date(), str(sid[j]), str(name[j]), side, round(q * f, 2), round(px / f, 2), f'=E{r}*F{r}',
                   round(pnl[0] - pnl[1], 0) if pnl else None, (round((pnl[0] - pnl[1]) / pnl[1], 4) if pnl and pnl[1] > 0 else None), why])
    for row in w4.iter_rows(min_row=2):
        row[0].number_format = 'yyyy-mm-dd'; row[4].number_format = '#,##0'; row[5].number_format = '#,##0.00'; row[6].number_format = '#,##0'
        row[7].number_format = '#,##0;[Red]-#,##0'; row[8].number_format = '0.0%;[Red]-0.0%'
        for c in row: c.font = F
    lr = w4.max_row
    w4.cell(lr + 2, 1, '已實現損益合計').font = Font(name='Arial', size=10, bold=True)
    w4.cell(lr + 2, 8, f'=SUM(H2:H{lr})').number_format = '#,##0;[Red]-#,##0'

    # 5) 說明
    w5 = wb.create_sheet('說明')
    notes = [f"策略：{sim.S['name']}", f"開始日：{cfg['start']}；期初資金：{cfg['capital']:,.0f}", f'資料日期：{d[i]:%Y-%m-%d}',
             '本檔每次執行 daily.bat／daily.sh 都會重寫；要自己加註記請另存新檔。',
             '股數、成交價為實際（未還原）數字；成本含手續費與滑價。',
             '市值以還原價計算，除權息後股數會略為增加（等同股利再投入）；均價因此會與券商帳上的均價不同。',
             '損益＝市值 − 成本（未實現）；已實現損益記在「交易紀錄」賣出列（平均成本法）。',
             '模擬成交價＝開盤價 ±0.30% 滑價；實際成交價可填入帳本資料夾的 fills_override.csv。']
    for k, t in enumerate(notes, start=1): w5.cell(k, 1, t).font = F
    w5.column_dimensions['A'].width = 100
    wb.save(path)
