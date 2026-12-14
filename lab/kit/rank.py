# 每日排名補空位型策略（X1、V4.1 等）：設定檔 kind＝"daily_rank"；合併多個子策略：kind＝"mix"。
# 第二階段驗收：x1.json、v41.json、small_combo.json 逐筆重現 L-113 新基準（lab/kit/test_kit_l113.py）。
#
# 每日流程（t 日；與 lab/core/sim.py 修正模式逐行對應）：
#   1. 下市 B 凍結部位在下市日回收。
#   2. 執行昨天排定的賣單（跌停鎖死、停牌、開盤無價且不可疑 → 留到下次）。
#   3. 執行昨天排定的買單（開盤＋滑價；漲停鎖死、停牌、開盤可疑不買）；每檔＝買前淨值 ÷ 名額（portfolio.size_atr 有值時再乘 min(1, size_atr ÷ 前一日 ATR%)，餘額留現金；L-199）。portfolio.hv_cap：高波動（前一日 ATR% ≥ hv_thr，預設 3.24%）持股最多幾檔，超過則改買下一名（L-300）。
#   4. 最後有效日：下市 A 以收盤出清；B 且跌停鎖死者凍結。
#   5. 收盤估值；依 exits 的順序檢查出場（第一個成立者），排定明天賣。停牌日只檢查時間類出場。
#   6. 有空位且 entry_block 為假：當日候選（rank 非空值）每檔以 daily_drop 機率略過，依排名補滿空位，排定明天買。
#
# exits 支援的種類（依列出順序檢查）：
#   trail_atr_pct  k、lo、hi：移動停損，寬度＝k × 進場前一日 ATR%，限 lo–hi（ATR% 缺值＝lo）；最高價含進場價。
#   breakeven      trigger、floor：最高收盤曾 ≥ 進場價 ×(1＋trigger) 後，收盤 < 進場價 ×(1＋floor) 出場。
#   max_hold       days：持有第 days 日（含進場日）出場。時間類（停牌日也檢查）。
#   market_flag    flag、min_days：大盤旗標為真且已持有 ≥ min_days 日出場。時間類。
#   bear_stop      flag、pct：進場前一日或當日旗標為真時，收盤 < 進場價 ×(1−pct) 出場。
#   hold_random    lo、hi：進場時抽持有天數 lo～hi−1（含進場日），到期出場。時間類。
#   stop_pct       pct：收盤 < 進場價 ×(1−pct) 出場（L-197 起）。
#   trail_after    act、back：最高收盤曾 ≥ 進場價 ×(1＋act) 後，收盤 < 最高收盤 ×(1−back) 出場（L-197 起）。
#   below_ma       n：還原收盤 < 還原收盤 n 日均線 出場（L-197 起）。
import numpy as np, pandas as pd
from data import Base

KNOWN = {'name', 'note', 'kind', 'start', 'signals', 'rank', 'entry_block', 'portfolio', 'exits', 'delist', 'costs', 'paths'}
SIGFLAG = {'BELOW200': ('below', 'xgate'), 'BEAR_MODE': ('bear_mode',), 'IAKF_OFF': ('off',)}   # 大盤旗標 → signals daily 欄（BELOW200＝指數 < rules.ma 日均線）
EXITS = {'trail_atr_pct', 'breakeven', 'max_hold', 'market_flag', 'bear_stop', 'hold_random', 'stop_pct', 'trail_after', 'below_ma'}
TIMED = {'max_hold', 'market_flag', 'hold_random'}


def check_spec(S):
    bad = set(S) - KNOWN
    if bad: raise ValueError(f'設定檔有引擎不認得的欄位：{sorted(bad)}')
    for e in S['exits']:
        if e['kind'] not in EXITS: raise ValueError(f"未支援的出場：{e['kind']}")
    if S.get('delist', {}).get('mode', 'A') not in ('A', 'B'): raise ValueError('delist.mode 只支援 A、B')
    bd = set(S.get('delist', {})) - {'mode', 'discount', 'overrides'}
    if bd: raise ValueError(f'delist 有引擎不認得的欄位：{sorted(bd)}')
    sg = S.get('signals')
    if sg is not None:
        if set(sg) - {'mode', 'rules'}: raise ValueError(f"signals 有引擎不認得的欄位：{sorted(set(sg) - {'mode', 'rules'})}")
        if sg.get('mode', 'fix') != 'fix': raise ValueError('signals.mode 只支援 fix')
    bp = set(S['portfolio']) - {'slots', 'daily_drop', 'size_atr', 'hv_cap', 'hv_thr'}
    if bp: raise ValueError(f'portfolio 有引擎不認得的欄位：{sorted(bp)}')


class RankSim:
    def __init__(self, S, B=None, force_signals=False):
        check_spec(S); self.S = S; self.B = B or Base(); B = self.B
        self.dates = B.dates; self.T = B.T; self.codes = B.keys
        self.s0 = int(self.dates.searchsorted(pd.Timestamp(S['start'])))
        g = B.get
        self.Ov, self.CA, self.Cf, self.VALID = g('OA32'), g('CA32'), g('CAff32'), g('VALID')
        if 'signals' in S:                                   # 第三階段：選股條件在設定檔（signals.rules）
            from data import sig_for
            sg = sig_for(B, S['signals'].get('rules'), force=force_signals); dl = sg['daily'].reindex(self.dates)
            def flag(nm):
                if nm not in SIGFLAG: return np.asarray(g(nm), bool)
                a = np.zeros(self.T, bool)
                for c in SIGFLAG[nm]: a |= dl[c].to_numpy(bool)
                return a
            self.ATRP, self.RK = np.asarray(sg['ATRP'], np.float32), np.asarray(sg[S['rank']], np.float32)
        else:
            flag = lambda nm: np.asarray(g(nm), bool)
            self.ATRP, self.RK = g('ATRP'), g(S['rank'])
        self.LD, self.LU, self.OSUS = g('LDL'), g('LUL'), g('OSUS')
        self.LAST, self.REL, self.STALE = g('LAST'), np.array(g('REL')), g('STALE20')
        self.block = flag(S['entry_block']) if S.get('entry_block') else np.zeros(self.T, bool)
        self.flags = {e['flag']: flag(e['flag']) for e in S['exits'] if 'flag' in e}
        ov = S.get('delist', {}).get('overrides')                # L-162：主檔缺下市日者，暫補公開下市日（只影響 B 的回收日）
        self.overridden = []
        if ov:
            import json
            from data import LAB
            od = json.loads((LAB.parent / ov).read_text(encoding='utf-8'))['dates']
            for k, dd in od.items():
                for j in np.nonzero(self.codes == k)[0]:
                    self.REL[j] = min(int(self.dates.searchsorted(pd.Timestamp(dd))), self.T); self.overridden.append((k, dd))
        c = S['costs']; self.FEE, self.TAX, self.SLIP = c['fee'], c['tax'], c['slip']
        dl = S.get('delist', {'mode': 'A'}); self.dmode = dl.get('mode', 'A'); self.disc = dl.get('discount', 0.0)

    def _sellable(self, t, j):
        return self.VALID[t, j] and not self.LD[t, j] and (np.isfinite(self.Ov[t, j]) or self.OSUS[t, j])

    def _sellpx(self, t, j):
        return (self.CA[t, j] if self.OSUS[t, j] or not np.isfinite(self.Ov[t, j]) else self.Ov[t, j]) * (1 - self.SLIP)

    def _buyable(self, t, j):
        px = self.Ov[t, j]
        if np.isnan(px) or self.LU[t, j]: return False
        return bool(self.VALID[t, j]) and not self.OSUS[t, j]

    def _init(self, p, t, j, rng):
        """進場時依出場規則記錄所需狀態（t＝進場日；訊號日＝t−1）。"""
        for e in self.S['exits']:
            k = e['kind']
            if k == 'trail_atr_pct':
                d = self.ATRP[t - 1, j] * e['k']; p['d'] = e['lo'] if not np.isfinite(d) else min(max(d, e['lo']), e['hi']); p['hi'] = p['px']
            elif k == 'bear_stop': p['bear'] = bool(self.flags[e['flag']][t - 1]); p['vd'] = e['pct']
            elif k == 'hold_random': p['hold'] = int(rng.integers(e['lo'], e['hi']))
            elif k == 'trail_after': p['hi'] = p['px']

    def _exit(self, p, t, j, cc, timed_only):
        held = t - p['t0'] + 1
        for e in self.S['exits']:
            k = e['kind']
            if timed_only and k not in TIMED: continue
            if k == 'trail_atr_pct':
                if cc < p['hi'] * (1 - p['d']): return e['why']
            elif k == 'breakeven':
                if p['hi'] >= p['px'] * (1 + e['trigger']) and cc < p['px'] * (1 + e['floor']): return e['why']
            elif k == 'max_hold':
                if held >= e['days']: return e['why']
            elif k == 'market_flag':
                if self.flags[e['flag']][t] and t - p['t0'] >= e['min_days']: return e['why']
            elif k == 'bear_stop':
                if (self.flags[e['flag']][t] or p['bear']) and cc < p['px'] * (1 - p['vd']): return e['why']
            elif k == 'hold_random':
                if held >= p['hold']: return e['why']
            elif k == 'stop_pct':
                if cc < p['px'] * (1 - e['pct']): return e['why']
            elif k == 'trail_after':
                if p['hi'] >= p['px'] * (1 + e['act']) and cc < p['hi'] * (1 - e['back']): return e['why']
            elif k == 'below_ma':
                ma = self._ma(e['n'])
                if np.isfinite(ma[t, j]) and self.Cf[t, j] < ma[t, j]: return e['why']
        return None

    def _ma(self, n):
        if not hasattr(self, '_MA'): self._MA = {}
        if n not in self._MA:
            self._MA[n] = pd.DataFrame(np.where(self.VALID, self.Cf, np.nan)).ffill().rolling(n, min_periods=n).mean().to_numpy()
        return self._MA[n]

    def path(self, p_, end=None, ban=None, seed_base=1000):
        """第 p_ 條擾動路徑：起始日錯開 p_ mod 20、種子 1000＋p_、每日候選以 daily_drop 機率略過（L-113 1b）。
        seed_base：種子起點（預設 1000＝L-113；M-260 換種子量測雜訊）。
        回傳（日報酬 Series、交易紀錄 list、持股比例 Series）；交易紀錄欄位同 lab/core/sim.py。"""
        S = self.S; n = S['portfolio']['slots']; drop = S['portfolio'].get('daily_drop', 0.0); szt = S['portfolio'].get('size_atr'); hvc = S['portfolio'].get('hv_cap'); hvt = S['portfolio'].get('hv_thr', 0.0324)
        rng = np.random.default_rng(seed_base + p_); dates = self.dates; T_ = self.T if end is None else end
        s0 = self.s0 + p_ % 20; Ov, Cf, CA, RK, VALID = self.Ov, self.Cf, self.CA, self.RK, self.VALID
        FEE, TAX, SLIP = self.FEE, self.TAX, self.SLIP
        cash = 1.0; pos = {}; sell, buy = {}, []; eq = np.full(self.T, np.nan); ex = np.full(self.T, np.nan); tr = []
        trail = any(e['kind'] in ('trail_atr_pct', 'trail_after') for e in S['exits'])

        def close(j, p, t, px, why):
            cash_in = p['sh'] * px * (1 - FEE - TAX)
            tr.append((self.codes[j], dates[p['t0']], dates[t], p['own'] / p['E'], cash_in / p['own'] - 1, t - p['t0'], why, p['st'], p.get('lk', False)))
            return cash_in

        def val(p, j, t): return p['sh'] * (p['val'] if p.get('dead') else Cf[t, j])

        for t in range(s0, T_):
            for j in [j for j, p in pos.items() if p.get('dead') and t >= p['rel']]:
                p = pos.pop(j); cash += close(j, p, t, p['val'], '下市回收')
            keep = {}
            for j, why in sell.items():
                if j not in pos or pos[j].get('dead'): continue
                if not self._sellable(t, j): keep[j] = why; continue
                p = pos.pop(j); cash += close(j, p, t, self._sellpx(t, j), why)
            if buy:
                E = cash + sum(val(p, j, t - 1) for j, p in pos.items())
                for j in buy:
                    if j in pos or len(pos) >= n: continue
                    if not self._buyable(t, j): continue
                    hv = bool(np.isfinite(self.ATRP[t - 1, j]) and self.ATRP[t - 1, j] >= hvt)
                    if hvc is not None and hv and sum(1 for q in pos.values() if q.get('hv')) >= hvc: continue   # L-300：高波動名額上限
                    px = Ov[t, j] * (1 + SLIP); sc = 1.0
                    if szt is not None:                              # L-199：部位依進場前一日 ATR% 縮小（目標÷ATR%，上限 1；ATR 缺值＝1），餘額留現金
                        a_ = self.ATRP[t - 1, j]; sc = 1.0 if not (np.isfinite(a_) and a_ > 0) else min(1.0, szt / float(a_))
                    own = min(E / n * sc, cash)
                    if own <= 0: break
                    p = dict(sh=own * (1 - FEE) / px, t0=t, px=px, own=own, E=E, st=False)
                    p['hv'] = hv; self._init(p, t, j, rng); pos[j] = p; cash -= own
            sell, buy = keep, []
            for j in [j for j in pos if self.LAST[j] == t and not pos[j].get('dead')]:
                p = pos[j]; lk = bool(self.LD[t, j]); p['lk'] = lk
                if self.dmode == 'B' and lk: p['dead'] = True; p['val'] = CA[t, j] * (1 - self.disc); p['rel'] = self.REL[j]
                else: pos.pop(j); cash += close(j, p, t, CA[t, j] * (1 - SLIP), '下市出清'); sell.pop(j, None)
            mv_ = sum(val(p, j, t) for j, p in pos.items()); eq[t] = cash + mv_; ex[t] = mv_ / eq[t]
            for j, p in pos.items():
                if p.get('dead'): continue
                if self.STALE[t, j]: p['st'] = True
                if not VALID[t, j]:
                    w = self._exit(p, t, j, None, True)
                    if w: sell[j] = w
                    continue
                cc = CA[t, j]
                if np.isnan(cc): continue
                if trail: p['hi'] = max(p['hi'], cc)
                w = self._exit(p, t, j, cc, False)
                if w: sell[j] = w
            free = n - len(pos) + len(set(sell) & set(pos))
            if free > 0 and not self.block[t]:
                cnd = np.where(~np.isnan(RK[t]))[0]
                if ban is not None: cnd = cnd[~np.isin(cnd, ban)]
                if drop: cnd = cnd[rng.random(len(cnd)) >= drop]
                buy = [j for j in cnd[np.argsort(RK[t, cnd])] if j not in pos and j not in sell]
                if hvc is not None:                                  # L-300：高波動（決策日 ATR% ≥ hv_thr）最多 hv_cap 檔，含續抱者
                    k_ = sum(1 for j, q in pos.items() if q.get('hv') and j not in sell); bb = []
                    for j in buy:
                        if np.isfinite(self.ATRP[t, j]) and self.ATRP[t, j] >= hvt:
                            if k_ >= hvc: continue
                            k_ += 1
                        bb.append(j)
                    buy = bb
                buy = buy[:free]
        for j, p in pos.items():
            close(j, p, T_ - 1, p['val'] if p.get('dead') else Cf[T_ - 1, j] * (1 - SLIP), '期末未平倉')
        return (pd.Series(eq, index=dates).dropna().pct_change().fillna(0), tr, pd.Series(ex, index=dates).dropna())

    def run(self, npaths=None, **kw):
        npaths = npaths or self.S.get('paths', 100)
        R = [self.path(p, **kw) for p in range(npaths)]
        return dict(paths=[r for r, _, _ in R], trades=[t for _, t, _ in R], expo=[x for _, _, x in R],
                    mean=pd.concat([r for r, _, _ in R], axis=1).fillna(0).mean(axis=1))


def mix_series(parts, weights):
    """各子帳戶日報酬合併，每月第一個交易日再平衡回目標權重（同 lab/core/sim.py mix）。"""
    al = pd.concat(parts, axis=1).fillna(0); v = list(weights); out = np.empty(len(al))
    m = al.index.to_period('M'); R = al.values
    for i in range(len(al)):
        if i > 0 and m[i] != m[i - 1]:
            tot = 0.0
            for x in v: tot += x
            v = [tot * w for w in weights]
        prev = 0.0
        for x in v: prev += x
        v = [x * (1 + R[i, k]) for k, x in enumerate(v)]
        now = 0.0
        for x in v: now += x
        out[i] = now / prev - 1
    return pd.Series(out, index=al.index)


class MixSim:
    def __init__(self, S, B=None):
        from engine import load_spec
        bad = set(S) - {'name', 'note', 'kind', 'parts', 'rebalance', 'paths'}
        if bad: raise ValueError(f'設定檔有引擎不認得的欄位：{sorted(bad)}')
        if S.get('rebalance') != 'monthly_first_day': raise ValueError('mix 只支援 rebalance＝monthly_first_day')
        self.S = S; self.B = B or Base()
        self.subs = [RankSim(load_spec(p['spec']), self.B) for p in S['parts']]
        self.w = [p['weight'] for p in S['parts']]
        if abs(sum(self.w) - 1) > 1e-12: raise ValueError('mix 權重合計必須為 1')

    def run(self, npaths=None, **kw):
        npaths = npaths or self.S.get('paths', 100)
        subs = [s.run(npaths, **kw) for s in self.subs]
        paths = [mix_series([o['paths'][i] for o in subs], self.w) for i in range(npaths)]
        return dict(paths=paths, parts=subs, mean=pd.concat(paths, axis=1).fillna(0).mean(axis=1))
