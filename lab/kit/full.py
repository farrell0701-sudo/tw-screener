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
    if S['execution'] not in ('E1', 'E1b'): raise ValueError('monthly_full 只支援 execution＝E1／E1b')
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
        self._lists = {}; self.EXE = S['execution']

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
        self.psell = {}; self.pbuy = {}; self.ptop = {}; self.log = []; self.target = None; self.override = {}
        self.flow_at = {}; self.pw = 0.0; self.fin = 0.0; self.flowlog = []   # 資金異動：換股日 t → 金額（正＝投入、負＝取出）；待取出；當日已執行淨額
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

    def _buy_scaled(self, i, bl, rest):
        """E1b：一批買單依可用現金等比例縮小（含手續費、滑價）；沒買到的金額記入 rest（之後有現金時補買，到下次換股為止）。"""
        s = self.sim; need = sum(a for _, a, _ in bl) * (1 + s.SLIP) / (1 - s.FEE)
        sc = 1.0 if need <= 0 else min(1.0, max(self.cash, 0.0) / need)
        for j, a, why in bl:
            if a * sc > 0: self._buy(i, j, a * sc, why)
            left = a * (1 - sc)
            if left > 1e-9 * self.eqp: rest[j] = rest.get(j, 0.0) + left

    def _withdraw(self, i):
        if self.pw <= 0: return
        take = min(max(self.cash, 0.0), self.pw)
        if take > 0:
            self.cash -= take; self.pw -= take; self.fin -= take; self.flowlog.append((self.sim.dates[i], -take, '取出'))

    def step(self, i, s0):
        s = self.sim; sh = self.sh; V, OA, Cf, LV = s.V, s.OA, s.Cf, s.LASTV; self.fin = 0.0
        held = sh > 0; dl = held & (i > LV)
        for j in np.nonzero(dl)[0]:
            px = Cf[LV[j], j] * (1 - s.SLIP); self._book_sell(i, j, sh[j], px, '下市'); self.cash += sh[j] * px * (1 - s.FEE - s.TAX)
            self.log.append((s.dates[i], '賣', int(j), sh[j], px, '下市（最後有效日收盤）')); sh[j] = 0; self.psell.pop(j, None); self.pbuy.pop(j, None)
        t = i - 1
        if t in s.RD and t >= s0 - 1:
            self.psell.clear(); self.pbuy.clear(); self.ptop.clear()
            c = s.lists(t); c = c[self.rng.random(len(c)) >= self.skip]
            n = len(c); w = np.full(n, 1.0 / max(n, s.MINN)) if n else np.zeros(0)
            held = sh > 0; pxv = np.where(V[i] & (OA[i] > 0), OA[i], Cf[t])
            F = self.flow_at.get(t, 0.0)
            if F > 0: self.cash += F; self.fin += F; self.flowlog.append((s.dates[i], F, '投入'))
            elif F < 0: self.pw += -F
            eq = self.cash + float((sh[held] * pxv[held]).sum()) - self.pw     # 待取出的錢不再投入
            tgtv = np.zeros(s.N); tgtv[c] = w * max(eq, 0.0); self.target = (t, c, w)
            curv = sh * pxv
            for j in np.nonzero(held & (curv > tgtv + 1e-12))[0]:
                q = sh[j] - (tgtv[j] / pxv[j] if pxv[j] > 0 else 0.0); q = min(q, sh[j])
                if self.sellable(i, j): self._sell(i, j, q, '換股' if tgtv[j] == 0 else '調回目標')
                else: self.psell[j] = q
            self._withdraw(i)
            if s.EXE == 'E1':
                for j in np.nonzero(tgtv > curv + 1e-12)[0]:
                    amt = tgtv[j] - curv[j]
                    if self.buyable(i, j): self._buy(i, j, amt, '換股' if curv[j] == 0 else '調回目標')
                    else: self.pbuy[j] = amt
            else:                                            # E1b（L-185）：現金不足時所有買單等比例縮小，差額留待補買
                self.ptop.clear(); bl = []
                for j in np.nonzero(tgtv > curv + 1e-12)[0]:
                    amt = tgtv[j] - curv[j]
                    if self.buyable(i, j): bl.append((j, amt, '換股' if curv[j] == 0 else '調回目標'))
                    else: self.pbuy[j] = amt
                self._buy_scaled(i, bl, self.ptop)
        else:
            for j in list(self.psell):
                if self.sellable(i, j): q = min(self.psell.pop(j), sh[j]); self._sell(i, j, q, '重試賣出')
            self._withdraw(i)
            if s.EXE == 'E1':
                for j in list(self.pbuy):
                    if self.buyable(i, j): self._buy(i, j, self.pbuy.pop(j), '重試買進')
            else:
                bl = [(j, self.pbuy.pop(j), '重試買進') for j in list(self.pbuy) if self.buyable(i, j)]
                bl += [(j, self.ptop.pop(j), '補買') for j in list(self.ptop) if self.buyable(i, j) and self.cash > 0]
                self._buy_scaled(i, bl, self.ptop)
        held = sh > 0
        eq = self.cash + float((sh[held] * Cf[i, held]).sum()); r = (eq - self.fin) / self.eqp - 1; self.eqp = eq    # 報酬扣除當日資金異動（時間加權）
        return r


# ---------- 模擬交易（live.py 呼叫）：同一個 Account，無隨機略過、起始日不錯開 ----------

class FullBook:
    def __init__(self, sim, start, cash=1.0, flows=()):
        """flows：[(日期, 金額)]，正＝投入、負＝取出；在日期當天或之後的第一個換股日（收盤決定名單、隔天開盤執行）生效。"""
        self.sim = sim; self.i_start = int(sim.dates.searchsorted(pd.Timestamp(start)))
        self.A = Account(sim, cash, 0.0, np.random.default_rng(0)); self.equity = {}; self.capital = cash; self.flows = []
        rds = [t for t in sim.rd if t >= self.i_start - 1]
        for dt, amt in flows:
            k = [t for t in rds if sim.dates[t] >= pd.Timestamp(dt)]
            eff = k[0] if k else None
            if eff is not None: self.A.flow_at[eff] = self.A.flow_at.get(eff, 0.0) + float(amt)
            self.flows.append((pd.Timestamp(dt), float(amt), eff))

    def run_to(self, i_end):
        self.nav = {}; self.cashd = {}; self.nh = {}; self.fl = {}
        for i in range(self.i_start, i_end + 1):
            dt = self.sim.dates[i]; self.equity[dt] = self.A.step(i, self.i_start); self.nav[dt] = self.A.eqp
            self.cashd[dt] = self.A.cash; self.nh[dt] = int((self.A.sh > 0).sum()); self.fl[dt] = self.A.fin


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
        if A.pbuy or A.psell or A.ptop:
            L.append('## 明天開盤要重試的單\n')
            for j, q in A.psell.items(): L.append(f'- 賣 {sid[j]} {name[j]}：{q:,.0f} 股')
            for j, a in A.pbuy.items(): L.append(f'- 買 {sid[j]} {name[j]}：約 {a:,.0f} 元')
            for j, a in A.ptop.items(): L.append(f'- 補買 {sid[j]} {name[j]}：約 {a:,.0f} 元（有現金時，例如跌停股賣出後）')
            L.append('')
        if nxt: L.append(f'下次換股日：{sim.dates[nxt[0]]:%Y-%m-%d} 收盤後產生名單（隔天開盤執行）。\n')
    L += ['## 持股', '| 代碼 | 名稱 | 股數 | 收盤 | 市值 | 占權益 |', '|---|---|---|---|---|---|']
    for j, v in sorted(zip(held, mv), key=lambda x: -x[1]): L.append(f'| {sid[j]} | {name[j]} | {A.sh[j]:,.0f} | {Cf[i, j]:,.2f} | {v:,.0f} | {v / eq:.1%} |')
    return '\n'.join(L) + '\n'


SLIP_LIMIT = 0.003      # 第三關草案：實際成交比模型成交平均不利 ≤ 0.3%／邊（待登記確認）


def _rawaf(sim, B):
    Craw = np.asarray(B.P['C'], np.float64)
    def af(k, j):
        c = Craw[k, j]; a = sim.CA[k, j]; return a / c if (c > 0 and np.isfinite(a) and a > 0) else 1.0
    return af


def match_actual(bk, B, act, lag=(-1, 5)):
    """把券商實際成交（未還原價）對到模型成交：同代碼、同買賣，實際日期在模型日期的前 1 到後 5 個交易日內，取最近的一筆。
    回傳 (配對列表, 未配對實際成交, 未配對的模型成交)。只比價格；股數不同（整股／零股）不影響比對。"""
    sim = bk.sim; d = sim.dates; sid = [str(x) for x in B.sid]; col = {s_: j for j, s_ in enumerate(sid)}
    Oraw = np.asarray(B.P['O'], np.float64); af = _rawaf(sim, B); di = {dt: k for k, dt in enumerate(d)}
    pos = pd.Series(np.arange(len(d)), index=d)
    model = [(di[dt], side, j, why) for (dt, side, j, q, px, why) in bk.A.log if not why.startswith('下市')]
    used = set(); pairs = []; extra = []
    if act is None or not len(act): return pairs, extra, model
    g = act.assign(金額=act['股數'] * act['成交價']).groupby(['日期', '代碼', '買賣'], as_index=False).agg(
        股數=('股數', 'sum'), 金額=('金額', 'sum'), 名稱=('名稱', 'first'), 手續費=('手續費', 'sum'), 交易稅=('交易稅', 'sum'))
    for r in g.itertuples(index=False):
        ka = pos.asof(pd.Timestamp(r.日期)) if pd.Timestamp(r.日期) >= d[0] else None
        j = col.get(r.代碼)
        best = None
        if ka is not None and j is not None:
            for m, (k, side, jj, why) in enumerate(model):
                if m in used or jj != j or side != r.買賣: continue
                lg = int(ka) - k
                if lag[0] <= lg <= lag[1] and (best is None or abs(lg) < abs(best[1])): best = (m, lg)
        if best is None: extra.append(dict(日期=r.日期, 代碼=r.代碼, 名稱=r.名稱, 買賣=r.買賣, 股數=round(r.股數), 均價=round(r.金額 / r.股數, 2))); continue
        m, lg = best; used.add(m); k, side, j, why = model[m]
        ap = r.金額 / r.股數; op = Oraw[k, j]; sgn = 1 if side == '買' else -1
        mp = op * (1 + sgn * sim.SLIP)
        pairs.append(dict(模型日期=str(d[k].date()), 實際日期=r.日期, 差幾日=lg, 代碼=r.代碼, 名稱=r.名稱, 買賣=side, 原因=why, 實際股數=round(r.股數),
                          實際均價=round(ap, 2), 模型開盤價=round(float(op), 2), 模型成交價=round(float(mp), 2),
                          對開盤不利=round(sgn * (ap / op - 1), 5) if op > 0 else None, 對模型不利=round(sgn * (ap / mp - 1), 5) if mp > 0 else None,
                          實際費率=round((r.手續費 + r.交易稅) / r.金額, 5) if r.金額 > 0 and np.isfinite(r.手續費) else None,
                          k=k, j=int(j), adj=float(ap * af(k, j))))
    rest = [dict(日期=str(d[k].date()), 代碼=sid[j], 買賣=side, 原因=why) for m, (k, side, j, why) in enumerate(model) if m not in used]
    return pairs, extra, rest


def actual_summary(pairs, extra, rest, start, use_actual, first=None):
    if first: start = max(start, first)             # 「未下單」只算第一筆實際成交之後的模型成交
    v = [p['對模型不利'] for p in pairs if p['對模型不利'] is not None]; o = [p['對開盤不利'] for p in pairs if p['對開盤不利'] is not None]
    fr = [p['實際費率'] for p in pairs if p['實際費率'] is not None]
    pb = [p['對模型不利'] for p in pairs if p['買賣'] == '買' and p['對模型不利'] is not None]; ps = [p['對模型不利'] for p in pairs if p['買賣'] == '賣' and p['對模型不利'] is not None]
    mean = float(np.mean(v)) if v else None
    head = dict(已配對筆數=len(pairs), 平均對模型不利=round(mean, 5) if v else None, 平均對開盤不利=round(float(np.mean(o)), 5) if o else None,
                買進平均對模型不利=round(float(np.mean(pb)), 5) if pb else None, 賣出平均對模型不利=round(float(np.mean(ps)), 5) if ps else None,
                最差一筆=round(float(max(v)), 5) if v else None, 平均實際費率=round(float(np.mean(fr)), 5) if fr else None,
                判定=('—（尚無配對）' if mean is None else ('符合' if mean <= SLIP_LIMIT else '超過')) , 門檻=SLIP_LIMIT,
                非策略成交筆數=len(extra), 模型成交未下單筆數=len([r for r in rest if r['日期'] >= start]), 實際價回填=bool(use_actual))
    strip = lambda p: {k: v for k, v in p.items() if k not in ('k', 'j', 'adj')}
    return dict(摘要=head, 配對=[strip(p) for p in pairs], 非策略成交=extra[-300:], 模型未下單=[r for r in rest if r['日期'] >= start][-300:])


def snapshot(book_dir, sm):
    """L-186 必報：每個資料日第一次算出的結果存一列（之後重算不覆寫），驗收時與最終重播比較，量出資料事後修正的影響。"""
    f = book_dir / 'snapshots.csv'; a = sm['帳戶']; dt = sm['資料日期']
    if f.exists() and any(l.startswith(dt + ',') for l in f.read_text(encoding='utf-8-sig').splitlines()): return
    row = [dt, a['權益'], a['累計報酬'], a['大盤累計'], a['目前回撤'], a['持股檔數'], ' '.join(h['代碼'] for h in sm['持股'])]
    new = not f.exists()
    with open(f, 'a', encoding='utf-8-sig' if new else 'utf-8', newline='') as fh:
        if new: fh.write('資料日期,權益,累計報酬,大盤累計,目前回撤,持股檔數,持股\n')
        fh.write(','.join(str(x) for x in row) + '\n')


def live(book_dir, cfg, B, S, overrides, actual=None, use_actual=False):
    import json
    sim = FullSim(S, B); bk = FullBook(sim, cfg['start'], cash=cfg['capital'], flows=read_flows(book_dir))
    di = {d.strftime('%Y-%m-%d'): k for k, d in enumerate(sim.dates)}; af = _rawaf(sim, B)
    # 手動回填（fills_override.csv）填的是實際（未還原）價：換算成引擎用的還原價
    bk.A.override = {(di[a], j, sd): v * af(di[a], j) for (a, j, sd), v in overrides.items() if a in di}
    i_end = B.T - 1
    act_info = None
    if actual is not None and len(actual):
        probe = FullBook(sim, cfg['start'], cash=cfg['capital'], flows=read_flows(book_dir)); probe.A.override = dict(bk.A.override); probe.run_to(i_end)
        pairs, extra, rest = match_actual(probe, B, actual)
        if use_actual:                              # 實際價回填：只回填同一天成交的（不同天的仍用模型價，只做比對）
            for p in pairs:
                if p['差幾日'] == 0: bk.A.override.setdefault((p['k'], p['j'], 'buy' if p['買賣'] == '買' else 'sell'), p['adj'])
        act_info = actual_summary(pairs, extra, rest, cfg['start'], use_actual, first=str(actual['日期'].min()))
    bk.run_to(i_end); d = sim.dates[i_end]
    (book_dir / 'reports').mkdir(exist_ok=True); rep = report(bk, B, i_end)
    (book_dir / 'reports' / f'{d:%Y-%m-%d}.md').write_text(rep, encoding='utf-8')
    pd.DataFrame(bk.A.log, columns=['日期', '買賣', 'j', '股數', '價格', '原因']).assign(代碼=lambda x: B.sid[x.j]).drop(columns='j') \
        .to_csv(book_dir / 'ledger.csv', index=False, encoding='utf-8-sig')
    pd.Series(bk.equity).to_csv(book_dir / 'daily_return.csv', header=['日報酬'], encoding='utf-8-sig')
    try: write_xlsx(bk, B, i_end, cfg, book_dir / '模擬交易.xlsx')
    except PermissionError: print('！模擬交易.xlsx 正在 Excel 開著，這次沒有更新；關掉後再跑一次即可。')
    except ImportError: print('！缺少 openpyxl：請先執行 pip install openpyxl')
    sm = summary(bk, B, i_end, cfg); sm['實際成交'] = act_info
    if cfg.get('spec') == 'x_dh5':                  # 每月檢查：M-483 健康燈號、M-485 營收更正（失敗不影響帳本）
        try:
            import health; from panel import twdata_path
            sm['每月檢查'] = health.check(sim, B, twdata_path()); (book_dir / '每月檢查.md').write_text(sm['每月檢查']['文字'], encoding='utf-8')
        except Exception as ex: sm['每月檢查'] = None; print(f'！每月檢查沒有完成：{ex}')
    snapshot(book_dir, sm)
    (book_dir / 'summary.json').write_text(json.dumps(sm, ensure_ascii=False, default=str), encoding='utf-8')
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
    NDD = len(bk.nav) + 1
    ws.cell(tr + 2, 1, '累計淨投入（期初＋投入−取出）'); ws.cell(tr + 2, 7, f'=每日權益!N{NDD}')
    ws.cell(tr + 3, 1, '累計報酬率（時間加權）'); ws.cell(tr + 3, 7, f'=每日權益!D{NDD}')
    ws.cell(tr + 4, 1, '損益金額（權益−淨投入）'); ws.cell(tr + 4, 7, f'=G{tr + 1}-G{tr + 2}')
    ws.cell(tr + 5, 1, f"資料日期：{d[i]:%Y-%m-%d}；策略：{sim.S['name']}")
    for r in range(2, last + 1): ws.cell(r, 10, f'=G{r}/$G${tr + 1}')
    for row in ws.iter_rows():
        for c in row:
            c.font = H if c.row == 1 else (Font(name='Arial', size=10, bold=True) if c.row in (tr + 1, tr + 3, tr + 4) else F)
            if c.row == 1: continue
            if c.column in (3,): c.number_format = '#,##0'
            if c.column in (4, 5): c.number_format = '#,##0.00'
            if c.column in (6, 7, 8): c.number_format = '#,##0;[Red]-#,##0'
            if c.column in (9, 10): c.number_format = '0.0%;[Red]-0.0%'
    ws.cell(tr + 3, 7).number_format = '0.0%;[Red]-0.0%'; ws.cell(tr + 4, 7).number_format = '#,##0;[Red]-#,##0'; ws.cell(tr + 2, 7).number_format = '#,##0'

    # 2) 每日權益（含同資金的加權報酬指數、持股檔數、現金比例）
    w2 = wb.create_sheet('每日權益')
    sheet(w2, ['日期', '權益', '日報酬', '累計報酬', '績效高點', '回撤', '大盤（同資金）', '大盤累計', '累計超額', '持股檔數', '現金比例', '大盤日報酬', '資金異動', '累計淨投入', '損益金額'],
          [12, 12, 9, 10, 10, 9, 13, 10, 10, 9, 9, 10, 11, 12, 12])
    dates = list(bk.nav); cap = cfg['capital']; nd = len(dates); E_ = nd + 1
    trr = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), np.float64), index=d)
    for r, dt in enumerate(dates, start=2):
        p_ = f'B{r - 1}' if r > 2 else f'{cap}'
        w2.append([dt.to_pydatetime().date(), round(bk.nav[dt], 0), f'=(B{r}-M{r})/{p_}-1',
                   (f'=(1+D{r - 1})*(1+C{r})-1' if r > 2 else f'=C{r}'), (f'=MAX(E{r - 1},1+D{r})' if r > 2 else f'=MAX(1,1+D{r})'), f'=(1+D{r})/E{r}-1',
                   (f'=G{r - 1}*(1+L{r})+M{r}' if r > 2 else f'={cap}+M{r}'), (f'=(1+H{r - 1})*(1+L{r})-1' if r > 2 else 0), f'=D{r}-H{r}', bk.nh[dt],
                   f'=IFERROR({round(bk.cashd[dt], 0)}/B{r},0)', (round(float(trr.get(dt, 0.0)), 6) if r > 2 else 0),
                   round(bk.fl.get(dt, 0.0), 0), (f'=N{r - 1}+M{r}' if r > 2 else f'={cap}+M{r}'), f'=B{r}-N{r}'])
    for row in w2.iter_rows(min_row=2):
        row[0].number_format = 'yyyy-mm-dd'
        for k in (1, 6, 12, 13): row[k].number_format = '#,##0;[Red]-#,##0'
        row[14].number_format = '#,##0;[Red]-#,##0'; row[4].number_format = '0.000'
        for k in (2, 3, 5, 7, 8, 11): row[k].number_format = '0.00%;[Red]-0.00%'
        row[10].number_format = '0%'
        for c in row: c.font = F

    def line(title, cols, anchor, pct, h=8, legend=False):
        c = LineChart(); c.title = title; c.height = h; c.width = 16; c.roundedCorners = False
        for col in cols: c.add_data(Reference(w2, min_col=col, min_row=1, max_row=E_), titles_from_data=True)
        c.set_categories(Reference(w2, min_col=1, min_row=2, max_row=E_))
        c.x_axis.number_format = 'yyyy-mm'; c.x_axis.tickLblSkip = max(1, nd // 12); c.x_axis.tickMarkSkip = max(1, nd // 12); c.x_axis.tickLblPos = 'low'
        c.y_axis.number_format = '0%' if pct else '#,##0'; c.x_axis.delete = False; c.y_axis.delete = False; c.title.overlay = False
        if legend: c.legend.position = 'b'; c.legend.overlay = False
        else: c.legend = None
        w2.add_chart(c, anchor)
    if nd >= 2:
        line('資金曲線（策略 vs 大盤同資金）', (2, 7), 'N2', False, 9, True)
        line('回撤', (6,), 'N21', True, 7)
        line('現金比例', (11,), 'N36', True, 6)

    # 3) 月報酬（含大盤）
    w3 = wb.create_sheet('月報酬'); sheet(w3, ['月份', '月底權益', '月報酬', '累計報酬', '月底大盤（同資金）', '大盤月報酬', '月超額', '大盤累計', '當月資金異動'], [10, 12, 9, 10, 14, 10, 9, 10, 12])
    ms = pd.Series(bk.nav); me = ms.groupby(ms.index.to_period('M')).last()
    last_row = {m: max(k for k, dt in enumerate(dates, start=2) if dt.to_period('M') == m) for m in me.index}
    first_row = {m: min(k for k, dt in enumerate(dates, start=2) if dt.to_period('M') == m) for m in me.index}
    for r, (m, v) in enumerate(me.items(), start=2):
        lr = last_row[m]
        w3.append([str(m), f'=每日權益!B{lr}', (f'=(1+D{r})/(1+D{r - 1})-1' if r > 2 else f'=D{r}'), f'=每日權益!D{lr}',
                   f'=每日權益!G{lr}', (f'=(1+H{r})/(1+H{r - 1})-1' if r > 2 else f'=H{r}'), f'=C{r}-F{r}', f'=每日權益!H{lr}',
                   f'=SUM(每日權益!M{first_row[m]}:M{lr})'])
    for row in w3.iter_rows(min_row=2):
        row[1].number_format = '#,##0'; row[4].number_format = '#,##0'; row[8].number_format = '#,##0;[Red]-#,##0'
        for k in (2, 3, 5, 6, 7): row[k].number_format = '0.0%;[Red]-0.0%'
        for c in row: c.font = F
    nm_ = len(me); M_ = nm_ + 1
    if nm_ >= 1:
        bc = BarChart(); bc.title = '月報酬（策略 vs 大盤）'; bc.height = 8; bc.width = 16; bc.roundedCorners = False
        for col in (3, 6): bc.add_data(Reference(w3, min_col=col, min_row=1, max_row=M_), titles_from_data=True)
        bc.set_categories(Reference(w3, min_col=1, min_row=2, max_row=M_))
        bc.y_axis.number_format = '0%'; bc.x_axis.tickLblPos = 'low'; bc.y_axis.tickLblPos = 'nextTo'; bc.x_axis.delete = False; bc.y_axis.delete = False
        bc.legend.position = 'b'; bc.legend.overlay = False; bc.title.overlay = False
        w3.add_chart(bc, 'I2')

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

    # 5) 觀察重點（公式連到其他工作表；藍字＝回測參考值，可自行修改）
    w6 = wb.create_sheet('觀察重點', 1); T4 = w4.max_row - 2
    ref = {'x_dh5': dict(n=26.7, exp=0.939, ann=0.555, dd=-0.286), 'x': dict(n=42.8, exp=0.961, ann=0.458, dd=-0.286)}.get(cfg.get('spec'), dict(n=None, exp=None, ann=None, dd=None))
    D2, M2 = f'每日權益!$B$2:$B${E_}', f'月報酬!$C$2:$C${M_}'
    rows = [
        ('一、績效', None, None, None),
        ('交易日數', f'=COUNT({D2})', None, ''),
        ('總報酬', f'=INDEX(每日權益!$D$2:$D${E_},{nd})', None, ''),
        ('年化報酬', '=IFERROR((1+B4)^(252/B3)-1,0)', ref['ann'], '參考：L-182 保留集 2025-01～2026-11（滑價 0.30%）。期間短於一年時年化會誇大，先看總報酬。'),
        ('大盤同期報酬（加權報酬指數）', f'=INDEX(每日權益!$H$2:$H${E_},{nd})', None, '同一筆資金放大盤（含息）的報酬。'),
        ('累計超額（策略 − 大盤）', '=B4-B6', None, 'X 在 L-182 保留集大約與大盤持平（X 原版）或多 8.8pt（主候選）。'),
        ('最大回撤', f'=MIN(每日權益!$F$2:$F${E_})', ref['dd'], '參考：L-182 保留集最大回撤。'),
        ('目前回撤', f'=INDEX(每日權益!$F$2:$F${E_},{nd})', None, ''),
        ('Calmar（年化 ÷ 最大回撤）', '=IFERROR(B5/ABS(B8),0)', None, '至少滿一年才有意義。'),
        ('月勝率（月報酬 > 0）', f'=IFERROR(COUNTIF({M2},">0")/COUNT({M2}),0)', None, ''),
        ('贏大盤月份比例', f'=IFERROR(COUNTIF(月報酬!$G$2:$G${M_},">0")/COUNT(月報酬!$G$2:$G${M_}),0)', None, ''),
        ('二、風險警示', None, None, None),
        ('黃燈：回撤到達', -0.30, None, '2005–24 回測 X 最大回撤約 −27%～−31%（L-171），到這裡代表已接近歷史最差。'),
        ('紅燈：回撤到達', -0.35, None, 'L-182 判準上限。超過代表比回測任何時期都差，需停下檢查。'),
        ('目前狀態', '=IF(B9<=B15,"紅燈",IF(B9<=B14,"黃燈","正常"))', None, ''),
        ('三、擇時與持股', None, None, None),
        ('平均持股檔數', f'=AVERAGE(每日權益!$J$2:$J${E_})', ref['n'], '參考：L-182 保留集、不隨機略過的單一路徑（獨立複核）；模擬交易不略過任何股票，所以檔數比 300 路徑中位數多約 25%。'),
        ('目前持股檔數', f'=INDEX(每日權益!$J$2:$J${E_},{nd})', None, ''),
        ('平均現金比例', f'=AVERAGE(每日權益!$K$2:$K${E_})', (1 - ref['exp']) if ref['exp'] else None, '參考：同上單一路徑。大盤轉弱時現金應自動升高（隱含擇時，M-262）；若空頭時仍滿倉要留意。'),
        ('四、交易', None, None, None),
        ('買進筆數', f'=COUNTIF(交易紀錄!$D$2:$D${T4 + 1},"買")', None, ''),
        ('賣出筆數', f'=COUNTIF(交易紀錄!$D$2:$D${T4 + 1},"賣")', None, ''),
        ('已實現勝率', f'=IFERROR(COUNTIF(交易紀錄!$H$2:$H${T4 + 1},">0")/COUNT(交易紀錄!$H$2:$H${T4 + 1}),0)', None, '回測每月約 53% 的持股賺錢（M-283），勝率不高是正常的。'),
        ('平均獲利（元）', f'=IFERROR(AVERAGEIF(交易紀錄!$H$2:$H${T4 + 1},">0"),0)', None, ''),
        ('平均虧損（元）', f'=IFERROR(AVERAGEIF(交易紀錄!$H$2:$H${T4 + 1},"<0"),0)', None, ''),
        ('盈虧比', '=IFERROR(B25/ABS(B26),0)', None, 'X 靠少數大賺的股票，盈虧比應明顯 > 1。'),
        ('前 3 大獲利占已實現總損益', f'=IFERROR((LARGE(交易紀錄!$H$2:$H${T4 + 1},1)+LARGE(交易紀錄!$H$2:$H${T4 + 1},2)+LARGE(交易紀錄!$H$2:$H${T4 + 1},3))/SUM(交易紀錄!$H$2:$H${T4 + 1}),0)', None, '右尾集中度：X 的報酬來自少數股票（M-280、M-293），比例高是正常；若長期為負代表沒抓到右尾。'),
        ('漲停買不到後重試成交筆數', f'=COUNTIF(交易紀錄!$J$2:$J${T4 + 1},"重試買進")', None, '一字漲停買不到、隔天以後才買到（L-171）。'),
        ('跌停賣不掉後重試成交筆數', f'=COUNTIF(交易紀錄!$J$2:$J${T4 + 1},"重試賣出")', None, ''),
        ('月週轉率', f'=IFERROR(SUMPRODUCT(交易紀錄!$G$2:$G${T4 + 1})/AVERAGE({D2})/MAX(1,COUNT({M2})),0)', 1.71, '參考：X 原版回測每月 171%（L-180）。週轉越高，滑價越吃報酬（每邊多 0.15% 約年化少 4pt）。'),
        ('五、執行與 6 個月檢查', None, None, None),
        ('實際成交價已填筆數（fills_override）', len(A.override), None, '填入實際成交價後，模擬帳才反映真實滑價；建議每筆都填。'),
        ('開始日', pd.Timestamp(cfg['start']).date(), None, ''),
        ('滿 6 個月日', '=EDATE(B34,6)', None, 'L-109 第三關：模擬交易至少 6 個月。'),
        ('資料日期', f'=INDEX(每日權益!$A$2:$A${E_},{nd})', None, ''),
        ('是否已滿 6 個月', '=IF(B36>=B35,"已滿","未滿")', None, '第三關的通過標準須在滿 6 個月前事前登記（尚未登記）。'),
    ]
    w6.append(['項目', '目前', '回測參考', '說明']); 
    for c, wdt in zip(w6[1], (30, 14, 12, 90)): c.font = H; c.fill = HF; w6.column_dimensions[c.column_letter].width = wdt
    pct_rows = {4, 5, 6, 7, 8, 9, 11, 12, 14, 15, 20, 24, 28, 31}
    for k, (lab, v, rf, note) in enumerate(rows, start=2):
        w6.cell(k, 1, lab); w6.cell(k, 2, v); w6.cell(k, 3, rf); w6.cell(k, 4, note)
        sec = v is None and rf is None and note is None
        for col in range(1, 5):
            c = w6.cell(k, col); c.font = Font(name='Arial', size=10, bold=True) if sec else F
        if k in pct_rows:
            for col in (2, 3): w6.cell(k, col).number_format = '0.0%;[Red]-0.0%'
        elif k in (25, 26): w6.cell(k, 2).number_format = '#,##0;[Red]-#,##0'
        elif k in (34, 35, 36): w6.cell(k, 2).number_format = 'yyyy-mm-dd'
        elif k in (10, 27): w6.cell(k, 2).number_format = '0.00'
        elif k in (18, 19): w6.cell(k, 2).number_format = '0.0'; w6.cell(k, 3).number_format = '0.0'
        if rf is not None or k in (14, 15): w6.cell(k, 3 if rf is not None else 2).font = Font(name='Arial', size=10, color='0000FF')
    from openpyxl.formatting.rule import CellIsRule
    w6.conditional_formatting.add('B16', CellIsRule(operator='equal', formula=['"紅燈"'], fill=PatternFill('solid', start_color='FFC7CE')))
    w6.conditional_formatting.add('B16', CellIsRule(operator='equal', formula=['"黃燈"'], fill=PatternFill('solid', start_color='FFEB9C')))
    w6.freeze_panes = 'A2'

    # 5) 說明
    w5 = wb.create_sheet('說明')
    notes = [f"策略：{sim.S['name']}", f"開始日：{cfg['start']}；期初資金：{cfg['capital']:,.0f}", f'資料日期：{d[i]:%Y-%m-%d}',
             '本檔每次執行 daily.bat／daily.sh 都會重寫；要自己加註記請另存新檔。',
             '股數、成交價為實際（未還原）數字；成本含手續費與滑價。',
             '市值以還原價計算，除權息後股數會略為增加（等同股利再投入）；均價因此會與券商帳上的均價不同。',
             '損益＝市值 − 成本（未實現）；已實現損益記在「交易紀錄」賣出列（平均成本法）。',
             '模擬成交價＝開盤價 ±0.30% 滑價；實際成交價可填入帳本資料夾的 fills_override.csv。',
             '大盤（同資金）＝把同樣的錢（含之後的投入與取出）放在加權報酬指數（含息）的金額，用來比較。',
             '累計報酬、月報酬、回撤都用時間加權（扣除資金投入與取出的影響）；損益金額＝權益 − 累計淨投入。',
             '資金異動：在帳本資料夾的 cashflows.csv（或電腦程式的「資金異動」頁）登記；在登記日當天或之後的第一個換股日收盤後納入名單計算、隔天開盤執行。取出時若現金不足（例如跌停賣不掉），先取現金、其餘等賣出後再取。',
             '觀察重點：藍字是回測參考值（可自行修改，例如警戒線）；黑字是自動計算。']
    for k, t in enumerate(notes, start=1): w5.cell(k, 1, t).font = F
    w5.column_dimensions['A'].width = 100
    wb.save(path)


def read_flows(book_dir):
    """帳本資料夾的 cashflows.csv（日期、類型＝投入／取出、金額、備註）→ [(日期, 金額)]，取出為負。"""
    f = book_dir / 'cashflows.csv'
    if not f.exists(): return []
    d = pd.read_csv(f, dtype=str, encoding='utf-8-sig').fillna('')
    out = []
    for _, r in d.iterrows():
        try: amt = float(str(r['金額']).replace(',', ''))
        except ValueError: continue
        if amt <= 0: continue
        out.append((r['日期'], -amt if str(r['類型']).strip() == '取出' else amt))
    return out


def next_rebalance_guess(after, day=10):
    """資料最後一天之後的下一個換股日（日期 > day 的第一個平日；不含國定假日，僅供預估）。"""
    x = pd.Timestamp(after) + pd.Timedelta(days=1)
    while True:
        m0 = x.replace(day=day + 1) if x.day <= day else (x + pd.offsets.MonthBegin(1)).replace(day=day + 1)
        c = m0
        while c.weekday() >= 5: c += pd.Timedelta(days=1)
        if c > pd.Timestamp(after): return c
        x = c + pd.Timedelta(days=1)


def summary(bk, B, i, cfg):
    """電腦程式（app.py）讀取的資料：帳戶、持股、明天的單、資金異動、權益序列、月報酬、交易紀錄。"""
    sim = bk.sim; A = bk.A; sid = B.sid; d = sim.dates; Cf = sim.Cf
    name = B.P['meta']['name'].astype(str).to_numpy() if 'name' in B.P['meta'] else sid
    Craw = np.asarray(B.P['C'], np.float64)
    def af(k, j):
        c = Craw[k, j]; a = sim.CA[k, j]; return a / c if (c > 0 and np.isfinite(a) and a > 0) else 1.0
    dates = list(bk.nav); nav = pd.Series(bk.nav); ret = pd.Series(bk.equity); fl = pd.Series(bk.fl).reindex(nav.index).fillna(0)
    twr = (1 + ret).cumprod() - 1; peak = (1 + twr).cummax(); dd = (1 + twr) / peak - 1
    trr = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), np.float64), index=d).reindex(nav.index).fillna(0); trr.iloc[0] = 0
    bm = []; g = None
    for k, dt in enumerate(nav.index): g = (bk.capital + fl.iloc[k]) if k == 0 else g * (1 + trr.iloc[k]) + fl.iloc[k]; bm.append(g)
    btwr = (1 + trr).cumprod() - 1; netinv = bk.capital + fl.cumsum()
    cashr = pd.Series(bk.cashd).reindex(nav.index) / nav
    eq = float(nav.iloc[-1]); held = list(np.nonzero(A.sh > 0)[0]); held.sort(key=lambda j: -A.sh[j] * Cf[i, j])
    hold = []
    for j in held:
        f = af(i, j); shr = A.sh[j] * f; px = Cf[i, j] / f; mv = A.sh[j] * Cf[i, j]; c = A.cost[j]
        hold.append(dict(代碼=str(sid[j]), 名稱=str(name[j]), 股數=round(shr), 均價=round(c / shr, 2) if shr else 0, 現價=round(px, 2), 成本=round(c), 市值=round(mv),
                         損益=round(mv - c), 獲利率=round((mv - c) / c, 4) if c else 0, 占權益=round(mv / eq, 4)))
    orders = []; reb = i in sim.RD
    if reb:
        c = sim.lists(i); n = len(c); w = 1.0 / max(n, sim.MINN) if n else 0.0
        F = A.flow_at.get(i, 0.0); base = eq + max(F, 0.0) - max(-F, 0.0) - A.pw
        cur = {int(j): A.sh[j] * Cf[i, j] for j in held}; cs = set(int(x) for x in c)
        for j in sorted(cs | set(cur), key=lambda j: sid[j]):
            tg = w * base if j in cs else 0.0; cv = cur.get(j, 0.0); f = af(i, j); px = Cf[i, j] / f
            act = '賣出' if tg == 0 else ('買進' if cv == 0 else ('加碼' if tg > cv * 1.0001 else ('減碼' if tg < cv * 0.9999 else '不動')))
            orders.append(dict(代碼=str(sid[j]), 名稱=str(name[j]), 動作=act, 目前市值=round(cv), 目標金額=round(tg), 約股數=round(abs(tg - cv) / px) if px > 0 else None, 參考價=round(px, 2)))
    else:
        for j, q in A.psell.items(): f = af(i, j); orders.append(dict(代碼=str(sid[j]), 名稱=str(name[j]), 動作='重試賣出', 約股數=round(q * f), 目標金額=None))
        for j, a in A.pbuy.items(): orders.append(dict(代碼=str(sid[j]), 名稱=str(name[j]), 動作='重試買進', 目標金額=round(a), 約股數=round(a / (Cf[i, j] / af(i, j))) if Cf[i, j] > 0 else None))
        for j, a in A.ptop.items(): orders.append(dict(代碼=str(sid[j]), 名稱=str(name[j]), 動作='補買', 目標金額=round(a), 約股數=round(a / (Cf[i, j] / af(i, j))) if Cf[i, j] > 0 else None))
    nxt = [t for t in sim.rd if t > i]; nr = d[nxt[0]] if nxt else next_rebalance_guess(d[i], sim.S['rebalance']['day'])
    flows = []
    for dt, amt, eff in bk.flows:
        flows.append(dict(日期=str(dt.date()), 類型='投入' if amt > 0 else '取出', 金額=abs(amt),
                          生效換股日=(str(d[eff].date()) if eff is not None else f'{nr.date()}（預計）'), 狀態='已執行' if eff is not None and eff < i else '待執行'))
    ms = nav.groupby(nav.index.to_period('M')); tw = (1 + twr)
    mt = []
    prev_t, prev_b = 1.0, 1.0
    for m, g_ in ms:
        le = g_.index[-1]; t_ = tw.loc[le]; b_ = 1 + btwr.loc[le]
        mt.append(dict(月份=str(m), 月報酬=round(t_ / prev_t - 1, 4), 大盤=round(b_ / prev_b - 1, 4), 超額=round(t_ / prev_t - b_ / prev_b, 4), 資金異動=round(float(fl.loc[g_.index].sum())), 月底權益=round(float(g_.iloc[-1]))))
        prev_t, prev_b = t_, b_
    di = {dt: k for k, dt in enumerate(d)}; rl = {}
    for (dt, j, got, c, why) in A.real: rl.setdefault((dt, j), []).append((got, c))
    tr_ = []
    for (dt, side, j, q, px, why) in A.log:
        k = di[dt]; f = af(k, j); pn = rl.get((dt, j), [None]).pop(0) if side == '賣' and rl.get((dt, j)) else None
        tr_.append(dict(日期=str(dt.date()), 代碼=str(sid[j]), 名稱=str(name[j]), 買賣=side, 股數=round(q * f), 成交價=round(px / f, 2), 金額=round(q * px),
                        已實現損益=(round(pn[0] - pn[1]) if pn else None), 原因=why))
    real = [r['已實現損益'] for r in tr_ if r['已實現損益'] is not None]
    yel, red = -0.30, -0.35; cd = float(dd.iloc[-1])
    acc = dict(權益=round(eq), 現金=round(A.cash), 累計淨投入=round(float(netinv.iloc[-1])), 損益金額=round(eq - float(netinv.iloc[-1])),
               累計報酬=round(float(twr.iloc[-1]), 4), 大盤累計=round(float(btwr.iloc[-1]), 4), 累計超額=round(float(twr.iloc[-1] - btwr.iloc[-1]), 4),
               最大回撤=round(float(dd.min()), 4), 目前回撤=round(cd, 4), 燈號='紅燈' if cd <= red else ('黃燈' if cd <= yel else '正常'),
               現金比例=round(A.cash / eq, 4) if eq else 0, 持股檔數=len(held), 交易日數=len(nav), 待取出=round(A.pw),
               已實現勝率=round(sum(1 for x in real if x > 0) / len(real), 4) if real else None,
               月勝率=round(sum(1 for m in mt if m['月報酬'] > 0) / len(mt), 4) if mt else None)
    ser = dict(日期=[str(x.date()) for x in nav.index], 權益=[round(float(x)) for x in nav], 大盤同資金=[round(float(x)) for x in bm], 累計淨投入=[round(float(x)) for x in netinv],
               累計報酬=[round(float(x), 5) for x in twr], 大盤累計=[round(float(x), 5) for x in btwr], 回撤=[round(float(x), 5) for x in dd], 現金比例=[round(float(x), 4) for x in cashr])
    return dict(策略=sim.S['name'], 設定檔=cfg.get('spec'), 開始日=cfg['start'], 期初資金=cfg['capital'], 資料日期=str(d[i].date()), 今天是換股日=bool(reb),
                下次換股日=str(nr.date()), 帳戶=acc, 持股=hold, 明天的單=orders, 資金異動=flows, 序列=ser, 月報酬=mt, 交易紀錄=tr_[-800:])
