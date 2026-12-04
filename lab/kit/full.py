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

    def _bpx(self, i, j):
        o = self.override.get((i, int(j), 'buy')); return o if o is not None else self.sim.OA[i, j] * (1 + self.sim.SLIP)

    def _spx(self, i, j):
        o = self.override.get((i, int(j), 'sell'))
        if o is not None: return o
        s = self.sim; return (s.CA[i, j] if (s.OS[i, j] or not s.OA[i, j] > 0) else s.OA[i, j]) * (1 - s.SLIP)

    def buyable(self, i, j): s = self.sim; return s.V[i, j] and s.OA[i, j] > 0 and not s.LU[i, j] and not s.OS[i, j]

    def sellable(self, i, j): s = self.sim; return s.V[i, j] and not s.LD[i, j] and (s.OA[i, j] > 0 or s.OS[i, j])

    def _sell(self, i, j, q, why):
        s = self.sim; px = self._spx(i, j); self.cash += q * px * (1 - s.FEE - s.TAX); self.sh[j] -= q
        self.log.append((s.dates[i], '賣', int(j), q, px, why))

    def _buy(self, i, j, amt, why):
        s = self.sim; a = min(amt, self.cash * (1 - s.FEE) / (1 + s.SLIP))
        if a <= 0: return
        out = a * (1 + s.SLIP) / (1 - s.FEE); o = self.override.get((i, int(j), 'buy'))
        q = a / s.OA[i, j] if o is None else out * (1 - s.FEE) / o      # 有實際成交價時，股數依實際價計算
        self.sh[j] += q; self.cash -= out
        self.log.append((s.dates[i], '買', int(j), q, self._bpx(i, j), why))

    def step(self, i, s0):
        s = self.sim; sh = self.sh; V, OA, Cf, LV = s.V, s.OA, s.Cf, s.LASTV
        held = sh > 0; dl = held & (i > LV)
        for j in np.nonzero(dl)[0]:
            px = Cf[LV[j], j] * (1 - s.SLIP); self.cash += sh[j] * px * (1 - s.FEE - s.TAX)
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
        for i in range(self.i_start, i_end + 1): self.equity[self.sim.dates[i]] = self.A.step(i, self.i_start)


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
    if i_end in sim.RD:
        c = sim.lists(i_end); (book_dir / 'lists').mkdir(exist_ok=True)
        pd.DataFrame({'代碼': B.sid[c]}).to_csv(book_dir / 'lists' / f'{d:%Y-%m}.csv', index=False, encoding='utf-8-sig')
    return rep
