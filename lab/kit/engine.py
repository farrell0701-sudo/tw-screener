# 通用組合模擬：讀策略設定檔（lab/strategies/*.json）→ 每期候選名單 → 補空位持有 → 出場 → 大盤縮倉。
# 第一階段驗收：slow_info.json 必須逐筆重現 L-158 N10 主 A（lab/kit/test_kit.py）。
# 支援的設定欄位見 lab/kit/README.md；未支援的欄位會直接報錯，不會默默忽略。
import json, math
from pathlib import Path
import numpy as np, pandas as pd
from data import Base, LAB

KNOWN = {'name', 'note', 'start', 'universe', 'rebalance', 'filters', 'min_candidates', 'score', 'select',
         'portfolio', 'exit', 'gate', 'costs', 'paths', 'benchmark'}


def load_spec(path_or_name):
    p = Path(path_or_name)
    if not p.suffix: p = LAB / 'strategies' / f'{path_or_name}.json'
    S = json.loads(p.read_text(encoding='utf-8'))
    if S.get('kind') in ('daily_rank', 'mix', 'monthly_full'): return S     # 每日排名型與合併型由 rank.py 檢查欄位
    bad = set(S) - KNOWN
    if bad: raise ValueError(f'設定檔有引擎不認得的欄位：{sorted(bad)}')
    return S


def make_sim(path_or_name, B=None):
    """依設定檔 kind 建立模擬器：monthly（預設，slow_info 型）→ Sim；daily_rank → rank.RankSim；mix → rank.MixSim。"""
    S = load_spec(path_or_name) if not isinstance(path_or_name, dict) else path_or_name
    k = S.get('kind', 'monthly')
    if k == 'monthly': return Sim(S, B)
    import rank
    if k == 'daily_rank': return rank.RankSim(S, B)
    if k == 'mix': return rank.MixSim(S, B)
    if k == 'monthly_full':
        import full
        return full.FullSim(S, B)
    raise ValueError(f'未支援的 kind：{k}')


def rebalance_days(B, S, t0):
    r = S['rebalance']
    if r['kind'] != 'monthly_first_after_day': raise ValueError(f"未支援的 rebalance：{r['kind']}")
    d = B.dates; ds = pd.Series(d, index=d); s = ds[ds.dt.day > r['day']]
    return [d.get_loc(x) for x in s.groupby(s.dt.to_period('M')).min() if x >= d[t0 - 30]]


def candidate_lists(B, S, rdays):
    """每個排序日的候選名單（由高到低）；同時回傳完整排序表，供執行程式與監控使用。"""
    U = B.get(S['universe']); lists, tables = {}, {}
    fac = {}
    for f in S.get('filters', []): fac[f['factor']] = B.get(f['factor'])
    for tm in S['score']['terms']: fac[tm['factor']] = B.get(tm['factor'])
    for t in rdays:
        jj = np.nonzero(U[t])[0]
        d = pd.DataFrame({'j': jj, **{k: np.asarray(v[t, jj], np.float64) for k, v in fac.items()}})
        for f in S.get('filters', []):
            if f['kind'] == 'drop_bottom_pct':
                if f.get('rank_within', 'universe') != 'universe': raise ValueError('drop_bottom_pct 只支援 rank_within=universe')
                pr = d[f['factor']].rank(pct=True); d = d[~(pr < f['pct'])]
            elif f['kind'] == 'require_notna': d = d[d[f['factor']].notna()]
            else: raise ValueError(f"未支援的 filter：{f['kind']}")
        d = d.copy()
        if len(d) < S.get('min_candidates', 1): lists[t] = []; tables[t] = d; continue
        sc = S['score']
        if sc['kind'] != 'mean_pct_rank': raise ValueError(f"未支援的 score：{sc['kind']}")
        cols = []
        for i, tm in enumerate(sc['terms']):
            c = f'_s{i}'; pr = d[tm['factor']].rank(pct=True)
            d[c] = pr if tm.get('dir', 1) > 0 else 1 - pr; cols.append(c)
        d['score'] = d[cols].mean(axis=1)
        if sc.get('drop_na', False): d = d.dropna(subset=['score'])
        d = d.sort_values('score', ascending=False)
        sel = S['select']; n = max(sel.get('min', 1), int(math.ceil(len(d) * sel['top_pct'])))
        lists[t] = d.j.to_numpy()[:n].tolist(); tables[t] = d
    return lists, tables


class Sim:
    def __init__(self, S, B=None):
        self.S = S; self.B = B or Base(); B = self.B
        self.dates = B.dates; self.T = B.T
        self.t0 = self.dates.searchsorted(pd.Timestamp(S['start']))
        self.VALID = B.get('VALID'); self.OA = B.get('OA'); self.ATR = B.get('ATR'); self.Cf = B.get('CAff'); self.lastv = B.get('LASTV')
        self.rdays = rebalance_days(B, S, self.t0); self.rd = np.array(self.rdays)
        self.lists, self.tables = candidate_lists(B, S, self.rdays)
        g = S.get('gate') or {}
        self.bear = np.asarray(B.get(g['signal']), bool) if g else np.zeros(self.T, bool)
        self.bear_scale = g.get('bear_scale', 1.0) if g else 1.0
        c = S['costs']; self.FEE, self.TAX, self.SLIP = c['fee'], c['tax'], c['slip']
        ex = S['exit']; self.k = ex['trail_atr']; self.maxh = ex['max_hold']
        self.maxhold_rule = ex.get('maxhold_rule', 'first_valid')   # legacy＝L-158 原程式（第 maxh 日停牌時不出場），只供重現
        self.CACHE = {}

    def trade(self, t, j):
        """t 日收盤決定、t+1 開盤買；回傳 (進場日, 出場日, 進價, 出價) 或 None。出場與組合無關，可快取。"""
        key = (t, j)
        if key in self.CACHE: return self.CACHE[key]
        VALID, OA, Cf, ATR, lastv, T = self.VALID, self.OA, self.Cf, self.ATR, self.lastv, self.T
        i0 = t + 1; res = None
        if i0 < T and VALID[i0, j] and OA[i0, j] > 0:
            px = OA[i0, j] * (1 + self.SLIP); hi = Cf[i0, j]; sw = self.k * ATR[t, j] if np.isfinite(ATR[t, j]) else 0.1 * Cf[t, j]
            legacy = self.maxhold_rule == 'legacy'
            for i in range(i0, min(T, i0 + self.maxh + 1) if legacy else T):
                if i > lastv[j]: res = (i0, lastv[j], px, Cf[lastv[j], j] * (1 - self.SLIP)); break
                if not VALID[i, j]: continue
                if (i - i0 == self.maxh) if legacy else (i - i0 >= self.maxh):
                    res = (i0, i, px, (OA[i, j] if OA[i, j] > 0 else Cf[i, j]) * (1 - self.SLIP)); break
                hi = max(hi, Cf[i, j])
                if Cf[i, j] < hi - sw and i + 1 < T:
                    n = i + 1
                    while n < T and n <= lastv[j] and not VALID[n, j]: n += 1
                    if n > lastv[j] or n >= T: n2 = min(lastv[j], T - 1); res = (i0, n2, px, Cf[n2, j] * (1 - self.SLIP))
                    else: res = (i0, n, px, (OA[n, j] if OA[n, j] > 0 else Cf[n, j]) * (1 - self.SLIP))
                    break
            if res is None: i = min(T - 1, lastv[j]); res = (i0, i, px, Cf[i, j] * (1 - self.SLIP))
        self.CACHE[key] = res; return res

    def path(self, p, lists=None):
        """第 p 條擾動路徑：起始日錯開 p mod 20、每個候選以 skip_prob 機率略過（種子 1000＋p）。"""
        S = self.S; pf = S['portfolio']; n = pf['slots']; m = self.bear_scale; skip = pf.get('skip_prob', 0.0)
        if pf.get('fill') != 'vacancy' or not pf.get('no_rebuy_same_period', False):
            raise ValueError('目前只支援 fill=vacancy 且 no_rebuy_same_period=true')
        lists = lists or self.lists; VALID, OA, Cf, T, dates, rd = self.VALID, self.OA, self.Cf, self.T, self.dates, self.rd
        FEE, TAX, SLIP = self.FEE, self.TAX, self.SLIP
        rng = np.random.default_rng(1000 + p); s0 = self.t0 + p % 20
        cash = 1.0; pos = {}; eqp = 1.0; ret = np.zeros(T); tr = []; banned = set(); cur = None; state = False
        for i in range(s0, T):
            for jj in [jj for jj, q in pos.items() if q['i1'] == i]:
                q = pos.pop(jj); cash += q['sh'] * q['ox'] * (1 - FEE - TAX); banned.add(jj)
            nb = bool(self.bear[i - 1]); mult = m if nb else 1.0
            if nb != state:
                for jj, q in pos.items():
                    if not (VALID[i, jj] and OA[i, jj] > 0): continue
                    tgt = q['full'] * mult; d = tgt - q['sh']
                    if d < 0: cash += -d * OA[i, jj] * (1 - SLIP) * (1 - FEE - TAX); q['sh'] = tgt
                    elif d > 0:
                        cost = d * OA[i, jj] * (1 + SLIP) / (1 - FEE)
                        if cost > cash: d = cash * (1 - FEE) / (OA[i, jj] * (1 + SLIP)); cost = cash
                        cash -= cost; q['sh'] += d
                state = nb
            t = i - 1; k_ = rd[rd <= t]
            if len(k_):
                r = int(k_[-1])
                if r != cur: cur = r; banned = set(jj for jj in banned if jj in pos)
                if len(pos) < n:
                    for j in lists[r]:
                        if len(pos) >= n: break
                        if j in pos or j in banned or rng.random() < skip: continue
                        x = self.trade(t, j)
                        if x is None: continue
                        i0, i1, px, ox = x; full_amt = eqp / n; amt = min(full_amt * mult, cash)
                        if amt <= 0 and mult > 0: break
                        full = full_amt * (1 - FEE) / px
                        if mult == 0: pos[j] = dict(sh=0.0, full=full, i1=i1, ox=ox)
                        else: cash -= amt; pos[j] = dict(sh=amt * (1 - FEE) / px, full=full, i1=i1, ox=ox)
                        tr.append((dates[i0], j, ox * (1 - FEE - TAX) / (px / (1 - FEE)) - 1, i1 - i0))
            eq = cash + sum(q['sh'] * Cf[i, jj] for jj, q in pos.items())
            ret[i] = eq / eqp - 1; eqp = eq
        return pd.Series(ret, index=dates).iloc[self.t0:], tr

    def run(self, npaths=None):
        npaths = npaths or self.S.get('paths', 100)
        R = [self.path(p) for p in range(npaths)]
        return dict(paths=[r for r, _ in R], trades=pd.DataFrame([x for _, tr in R for x in tr], columns=['d0', 'j', 'ret', 'hold']),
                    mean=pd.concat([r for r, _ in R], axis=1).mean(axis=1))


SEGS = (('2010–15', '2010-01-01', '2015-12-31'), ('2016–20', '2016-01-01', '2020-12-31'), ('2021–26', '2021-01-01', '2026-12-31'), ('2016–26', '2016-01-01', '2026-12-31'))


def stats(r, tr, lo, hi):
    r = r.loc[lo:hi]; tr = tr.reindex(r.index).fillna(0); n = len(r)
    eq = (1 + r).cumprod(); ann = eq.iloc[-1] ** (245 / n) - 1; dd = (eq / eq.cummax() - 1).min()
    tann = (1 + tr).prod() ** (245 / n) - 1
    return ann, dd, ann / -dd if dd < 0 else np.nan, ann - tann, tann


def report(sim, out):
    trp = pd.Series(sim.B.get('TAIEX_TR_RET'), index=sim.dates)
    st = {sg: np.median(np.array([stats(r, trp, lo, hi)[:4] for r in out['paths']]), axis=0) for sg, lo, hi in SEGS}
    return st
