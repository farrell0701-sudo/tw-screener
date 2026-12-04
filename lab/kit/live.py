# 模擬交易執行程式（與回測共用 lab/kit 引擎與策略設定檔）。
# 每個交易日收盤後跑一次：
#   1. 用今天的開盤價成交昨天排定的單（自動模擬成交；若 fills_override.csv 有填實際成交價，就用實際價）
#   2. 今天收盤記帳
#   3. 產生明天的單：出場（移動停損／持有上限）、大盤縮放、補空位買進
#   4. 排序日：存完整排序表、更新選股監控（名單組 vs 對照組）
# 一切紀錄放在「帳本資料夾」（--book），不可放進 tw-screener（公開 repo）。
# 用法見 lab/kit/README.md。
import sys, json, argparse
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Base, LAB
import engine


class Book:
    """逐日帳本。處理第 i 日的順序與 engine.Sim.path 相同：出場 → 大盤縮放 → 買進 → 收盤記帳 → 收盤後檢查停損。"""

    def __init__(self, sim, start, cash=1.0, delist='lastv'):
        self.sim = sim; self.S = sim.S; self.n = self.S['portfolio']['slots']; self.delist = delist
        self.i_start = sim.dates.searchsorted(pd.Timestamp(start))
        self.cash = cash; self.eqp = cash; self.pos = {}; self.banned = set(); self.cur = None; self.state = False
        self.log = []; self.equity = {}; self.overrides = {}
        st = sim.B.P['meta']['status'].astype(str).to_numpy()
        self.dl = set(np.nonzero(st != 'active')[0].tolist())   # 實盤：只有主檔標示非上市中者，才以最後交易日收盤出清

    def _px(self, i, j, side):
        o = self.overrides.get((self.sim.dates[i].strftime('%Y-%m-%d'), int(j), side))
        if o is not None: return o
        OA, Cf, SLIP = self.sim.OA, self.sim.Cf, self.sim.SLIP
        if side == 'buy': return OA[i, j] * (1 + SLIP)
        return (OA[i, j] if OA[i, j] > 0 else Cf[i, j]) * (1 - SLIP)

    def step(self, i):
        sim = self.sim; VALID, OA, Cf, T = sim.VALID, sim.OA, sim.Cf, sim.T
        FEE, TAX, SLIP = sim.FEE, sim.TAX, sim.SLIP; d = sim.dates[i]
        # 1) 出場（開盤；下市則以最後收盤）
        for j in list(self.pos):
            q = self.pos[j]; ox = None; why = None
            if VALID[i, j]:
                if q['pending']: ox, why = self._px(i, j, 'sell'), q['pending']
                elif i - q['i0'] >= sim.maxh: ox, why = self._px(i, j, 'sell'), '持有上限'
            if ox is None and (self.delist == 'lastv' or j in self.dl) and i == sim.lastv[j] and i < T - 1:
                ox, why = Cf[i, j] * (1 - SLIP), '下市'
            if ox is not None:
                self.pos.pop(j); self.cash += q['sh'] * ox * (1 - FEE - TAX); self.banned.add(j)
                self.log.append((d, 'sell', int(j), q['sh'], ox, why))
        # 2) 大盤縮放（依昨日收盤狀態）
        nb = bool(sim.bear[i - 1]); mult = sim.bear_scale if nb else 1.0
        if nb != self.state:
            for j, q in self.pos.items():
                if not (VALID[i, j] and OA[i, j] > 0): continue
                tgt = q['full'] * mult; dd = tgt - q['sh']
                if dd < 0:
                    self.cash += -dd * OA[i, j] * (1 - SLIP) * (1 - FEE - TAX); q['sh'] = tgt
                    self.log.append((d, 'sell', int(j), -dd, OA[i, j] * (1 - SLIP), '大盤縮倉'))
                elif dd > 0:
                    cost = dd * OA[i, j] * (1 + SLIP) / (1 - FEE)
                    if cost > self.cash: dd = self.cash * (1 - FEE) / (OA[i, j] * (1 + SLIP)); cost = self.cash
                    self.cash -= cost; q['sh'] += dd
                    self.log.append((d, 'buy', int(j), dd, OA[i, j] * (1 + SLIP), '大盤回補'))
            self.state = nb
        # 3) 補空位（依昨日收盤時有效的名單）
        t = i - 1; k_ = sim.rd[sim.rd <= t]
        if len(k_):
            r = int(k_[-1])
            if r != self.cur: self.cur = r; self.banned = set(j for j in self.banned if j in self.pos)
            if len(self.pos) < self.n:
                for j in sim.lists[r]:
                    if len(self.pos) >= self.n: break
                    if j in self.pos or j in self.banned: continue
                    if not (VALID[i, j] and OA[i, j] > 0): continue
                    px = self._px(i, j, 'buy'); full_amt = self.eqp / self.n; amt = min(full_amt * mult, self.cash)
                    if amt <= 0 and mult > 0: break
                    full = full_amt * (1 - FEE) / px; sh = 0.0 if mult == 0 else amt * (1 - FEE) / px
                    if mult != 0: self.cash -= amt
                    atr = sim.ATR[t, j]; sw = sim.k * atr if np.isfinite(atr) else 0.1 * Cf[t, j]
                    self.pos[j] = dict(sh=sh, full=full, i0=i, sw=sw, hi=-np.inf, pending=None)
                    self.log.append((d, 'buy', int(j), sh, px, '補空位'))
        # 4) 收盤記帳
        eq = self.cash + sum(q['sh'] * Cf[i, j] for j, q in self.pos.items())
        self.equity[d] = eq / self.eqp - 1; self.eqp = eq
        # 5) 收盤後：更新最高收盤、檢查移動停損（觸發＝下一個交易日開盤賣）
        for j, q in self.pos.items():
            if not VALID[i, j] or q['pending']: continue
            q['hi'] = max(q['hi'], Cf[i, j])
            if Cf[i, j] < q['hi'] - q['sw'] and i + 1 < T: q['pending'] = '移動停損'

    def run_to(self, i_end):
        for i in range(max(self.i_start, getattr(self, 'i_next', self.i_start)), i_end + 1): self.step(i)
        self.i_next = i_end + 1


# ---------- 實盤用：帳本資料夾的讀寫與每日報告 ----------

def monitor_row(sim, rp, r):
    """前一期名單 vs 對照組（剔除後全部候選）從 rp 收盤到 r 收盤的等權報酬。"""
    tb = sim.tables[rp]; Cf = sim.Cf
    if not len(tb): return None
    ret = pd.Series(Cf[r, tb.j.to_numpy()] / Cf[rp, tb.j.to_numpy()] - 1, index=tb.j.to_numpy())
    nsel = len(sim.lists[rp]); out = dict(期初=sim.dates[rp].date(), 期末=sim.dates[r].date())
    out['名單組'] = ret.reindex(sim.lists[rp]).mean(); out['對照組'] = ret.mean()
    for c, nm in (('_s0', '只用營收'), ('_s1', '只用散戶減少')):
        if c in tb: out[nm] = ret.reindex(tb.sort_values(c, ascending=False).j.to_numpy()[:nsel]).mean()
    out['差距'] = out['名單組'] - out['對照組']; return out


def report(book, B, i):
    sim = book.sim; d = sim.dates[i]; Cf = sim.Cf; sid = B.sid
    name = B.P['meta']['name'].astype(str).to_numpy() if 'name' in B.P['meta'] else sid
    ix = B.get('TAIEX_P'); m = sim.dates.to_period('M'); a = np.nonzero(m == m[i] - 1)[0]
    a0 = a[0] if len(a) else np.nonzero(m == m[i])[0][0]; w = ix[a0:i + 1]; line = (np.nanmax(w) + np.nanmin(w)) / 2
    bear = bool(sim.bear[i]); L = [f'# 慢資訊策略 每日報告 {d:%Y-%m-%d}\n']
    L.append(f'**大盤**：收盤 {ix[i]:,.0f}，多空點 {line:,.0f} → {"空頭（持股縮到 20%）" if bear else "多頭"}'
             + ('；**狀態改變：明天開盤' + ('每檔賣到 20%' if bear else '買回滿倉') + '**' if bear != book.state else '') + '\n')
    L.append(f'**帳戶**：權益 {book.eqp:,.0f}，現金 {book.cash:,.0f}，持股 {len(book.pos)}／{book.n} 檔\n')
    L += ['| 代碼 | 名稱 | 進場日 | 持有日 | 股數 | 收盤 | 最高收盤 | 停損價 | 明天動作 |', '|---|---|---|---|---|---|---|---|---|']
    sells = set()
    for j, q in book.pos.items():
        held = i - q['i0'] + 1; act = ''
        if q['pending']: act = f"開盤賣（{q['pending']}）"; sells.add(j)
        elif (i + 1) - q['i0'] >= sim.maxh: act = '開盤賣（持有上限）'; sells.add(j)
        L.append(f"| {sid[j]} | {name[j]} | {sim.dates[q['i0']]:%Y-%m-%d} | {held} | {q['sh']:,.0f} | {Cf[i, j]:,.2f} | {q['hi']:,.2f} | {q['hi'] - q['sw']:,.2f} | {act} |")
    k_ = sim.rd[sim.rd <= i]; vac = book.n - (len(book.pos) - len(sells))
    if len(k_) and vac > 0:
        r = int(k_[-1]); banned = book.banned | sells if r == book.cur else sells
        cand = [j for j in sim.lists[r] if j not in book.pos and j not in banned]
        amt = book.eqp / book.n * (sim.bear_scale if bear else 1.0)
        L += ['', f'**明天補空位**：{vac} 個，每檔約 {amt:,.0f} 元；依序買，買不到（停牌、無開盤價）就換下一檔：',
              '、'.join(f'{sid[j]} {name[j]}' for j in cand[:vac + 5])]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description='慢資訊策略模擬交易：每個交易日收盤後執行')
    ap.add_argument('--book', required=True, help='帳本資料夾（放在 tw-screener 之外）')
    ap.add_argument('--spec', default='slow_info'); ap.add_argument('--start', help='第一次建立帳本時：開始日期 YYYY-MM-DD')
    ap.add_argument('--capital', type=float, default=1_000_000)
    ap.add_argument('--use-actual', action='store_true', help='把帳本資料夾 actual_fills.csv 裡同一天的實際成交價寫回帳本（X 線）')
    a = ap.parse_args(); book_dir = Path(a.book).resolve()
    if LAB.parent in book_dir.parents or book_dir == LAB.parent: sys.exit('帳本資料夾不可放在 tw-screener 裡（公開 repo）。')
    B = Base(); S = engine.load_spec(a.spec)
    if S.get('kind') == 'monthly_full':                     # X 線（每月全部換股型）
        import full
        st_f = book_dir / 'state.json'
        if st_f.exists(): cfg = json.loads(st_f.read_text(encoding='utf-8'))
        else:
            if not a.start: sys.exit('第一次執行請加 --start YYYY-MM-DD（開始模擬的日期）')
            book_dir.mkdir(parents=True, exist_ok=True); cfg = dict(start=a.start, capital=a.capital, spec=a.spec)
            st_f.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
        if cfg.get('spec') != a.spec: sys.exit(f"這個帳本用的是 {cfg.get('spec')}，不是 {a.spec}")
        ov = {}; f = book_dir / 'fills_override.csv'
        if f.exists():
            o = pd.read_csv(f, dtype={'代碼': str}); col = {s_: j for j, s_ in enumerate(B.sid)}
            ov = {(r['日期'], col[r['代碼']], 'buy' if r['買賣'] == '買' else 'sell'): float(r['成交價']) for _, r in o.iterrows() if r['代碼'] in col}
        act = None; fa = book_dir / 'actual_fills.csv'
        if fa.exists(): act = pd.read_csv(fa, dtype={'代碼': str, '日期': str}, encoding='utf-8-sig')
        print(full.live(book_dir, cfg, B, S, ov, actual=act, use_actual=a.use_actual)); return
    sim = engine.Sim(S, B)
    st_f = book_dir / 'state.json'
    if st_f.exists(): cfg = json.loads(st_f.read_text(encoding='utf-8'))
    else:
        if not a.start: sys.exit('第一次執行請加 --start YYYY-MM-DD（開始模擬的日期）')
        book_dir.mkdir(parents=True, exist_ok=True); cfg = dict(start=a.start, capital=a.capital, spec=a.spec)
        st_f.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
    bk = Book(sim, cfg['start'], cash=cfg['capital'], delist='master')
    ov = book_dir / 'fills_override.csv'
    if ov.exists():
        o = pd.read_csv(ov, dtype={'代碼': str}); col = {s: j for j, s in enumerate(B.sid)}
        bk.overrides = {(r['日期'], col[r['代碼']], 'buy' if r['買賣'] == '買' else 'sell'): float(r['成交價']) for _, r in o.iterrows() if r['代碼'] in col}
    i_end = B.T - 1; bk.run_to(i_end)                      # 每次從開始日重播到最新一天（確定性，結果可重現）
    d = sim.dates[i_end]
    (book_dir / 'reports').mkdir(exist_ok=True)
    (book_dir / 'reports' / f'{d:%Y-%m-%d}.md').write_text(report(bk, B, i_end), encoding='utf-8')
    pd.DataFrame(bk.log, columns=['日期', '買賣', 'j', '股數', '價格', '原因']).assign(代碼=lambda x: B.sid[x.j]).drop(columns='j') \
        .to_csv(book_dir / 'ledger.csv', index=False, encoding='utf-8-sig')
    pd.Series(bk.equity).to_csv(book_dir / 'daily_return.csv', header=['日報酬'], encoding='utf-8-sig')
    rs = [r for r in sim.rdays if r >= bk.i_start - 1]
    mon = [x for x in (monitor_row(sim, rp, r) for rp, r in zip(rs[:-1], rs[1:])) if x]
    if mon: pd.DataFrame(mon).to_csv(book_dir / 'monitor.csv', index=False, encoding='utf-8-sig')
    if rs and rs[-1] == i_end:
        tb = sim.tables[i_end].copy(); tb['代碼'] = B.sid[tb.j]; tb['入選'] = tb.j.isin(sim.lists[i_end])
        (book_dir / 'lists').mkdir(exist_ok=True); tb.drop(columns='j').to_csv(book_dir / 'lists' / f'{d:%Y-%m}.csv', index=False, encoding='utf-8-sig')
    print(report(bk, B, i_end))


if __name__ == '__main__':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass
    main()
