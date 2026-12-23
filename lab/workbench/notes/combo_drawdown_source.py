# 觀察 O-128：定版合併版（T2 60%＋T1 40%）2016–24 回撤小靠什麼。拆：大盤本身、持股比例、選股、停損、兩策略互補。只用來解釋，不提名拿掉或修改任何規則。
import sys, copy, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, panel as PN, evalu as E
from rank import RankSim, mix_series
NP = 60; CUT = '2024-11-24'; SG = {'2005–15': ('2005-02-15', '2015-12-31'), '2016–24': ('2016-01-01', CUT)}; B = Base(); dt = pd.DatetimeIndex(B.dates); T = int(dt.searchsorted(pd.Timestamp(CUT), side='right'))
def spec(n, block=True, drop=()): s = copy.deepcopy(engine.load_spec(n)); s['exits'] = [e for e in s['exits'] if e['kind'] not in drop]; s['entry_block'] = s['entry_block'] if block else None; return s
WIDE = spec('x1', drop=('trail_atr_pct', 'breakeven')); WIDE['exits'].insert(0, {'kind': 'stop_pct', 'pct': .5, 'why': 'x'}); 
def cap20(s): s = copy.deepcopy(s); s['exits'] = [e for e in s['exits'] if e['kind'] not in ('trail_atr_pct', 'breakeven')]; [e.__setitem__('days', 20) for e in s['exits'] if e['kind'] == 'max_hold']; return s
SP = {'T2': spec('x1'), 'T2無閘門': spec('x1', False), 'T2無停損（抱20日）': cap20(spec('x1')), 'T2無閘門無停損（抱20日）': cap20(spec('x1', False)), 'T1': spec('v41'), 'T1無IAKF': spec('v41', False, ('market_flag',)), 'T1無空頭停損': spec('v41', drop=('bear_stop',)), 'T1全無': spec('v41', False, ('market_flag', 'bear_stop'))}
SIM = {k: RankSim(s, B) for k, s in SP.items()}
def one(a): r, tr, x = SIM[a[0]].path(a[1], end=T); return r, x, [q[6] for q in tr], [q[4] for q in tr]
if __name__ == '__main__':
    J = [(k, p) for k in SP for p in range(NP)]
    with Pool(2) as po: R = dict(zip(J, po.imap(one, J, chunksize=5)))
    tr = PN.load(['EMG'])['index']['TAIEX_TR'].reindex(dt).ffill()[:T]; m = tr.pct_change().fillna(0); C = np.asarray(B.get('CAff'), float)[:T]; V, U = np.asarray(B.get('VALID'), bool)[:T], np.asarray(B.get('U'), bool)[:T]
    rr = np.full_like(C, np.nan); rr[1:] = np.where((C[:-1] > 0) & V[1:] & U[:-1], C[1:] / C[:-1] - 1, np.nan); ew = pd.Series(np.nanmean(np.clip(rr, -.11, .11), 1), index=dt[:T]).fillna(0)
    P = lambda k: [R[(k, p)][0] for p in range(NP)]; X = lambda k: [R[(k, p)][1] for p in range(NP)]
    met = lambda L, s: np.nanmedian(np.array([E.met(r.loc[SG[s][0]:SG[s][1]])[:3] for r in L]), 0); fm = lambda v: '{:+.1%}／{:.1%}／{:.2f}'.format(*v); mix = lambda a, b: [mix_series([x, y], [.6, .4]) for x, y in zip(a, b)]
    def row(n, L): print(f'{n}: ' + '｜'.join(fm(met(L, s)) for s in SG))
    print('一、水準（年化／最大回撤／Calmar，60 路徑中位；2005–15｜2016–24/11）'); base = mix(P('T2'), P('T1')); row('大盤（含息）', [m]); row('一般股票等權', [ew]); row('定版', base); row('T2', P('T2')); row('T1', P('T1'))
    print('\n二、逐條拿掉（定版整體；只解釋、不提名）')
    for n, a, b in (('T2 不看 200 日線', 'T2無閘門', 'T1'), ('T2 不用停損、固定抱 20 日', 'T2無停損（抱20日）', 'T1'), ('T1 不看 IAKF', 'T2', 'T1無IAKF'), ('T1 不用空頭 5% 停損', 'T2', 'T1無空頭停損'), ('兩個大盤開關都拿掉', 'T2無閘門', 'T1無IAKF'), ('開關與停損全拿掉（只剩選股）', 'T2無閘門無停損（抱20日）', 'T1全無')): row(n, mix(P(a), P(b)))
    for k in SP: row('  單獨 ' + k, P(k))
    ex = lambda k: pd.concat(X(k), axis=1).mean(axis=1).reindex(dt[:T]).fillna(0); e2, e1 = ex('T2'), ex('T1'); ec = .6 * e2 + .4 * e1
    print('\n三、只留持股比例（昨日持股比例 × 指數；沒有選股）'); lagx = lambda k, i: [x.shift(1).reindex(dt[:T]).fillna(0) * i for x in X(k)]
    for n, i in (('大盤', m), ('一般股票等權', ew)): row(f'定版的持股比例 × {n}', mix(lagx('T2', i), lagx('T1', i)))
    print('平均持股比例 T2／T1／合併：' + '；'.join(f'{s} {e2.loc[a:b].mean():.0%}／{e1.loc[a:b].mean():.0%}／{ec.loc[a:b].mean():.0%}' for s, (a, b) in SG.items()))
    # 四、大盤跌 ≥10% 的每一段
    mb = pd.concat(base, axis=1).fillna(0).mean(axis=1); m2, m1 = (pd.concat(P(k), axis=1).fillna(0).mean(axis=1) for k in ('T2', 'T1')); c = tr / tr.iloc[0]; ep = []; pk = 0; lo = 0
    for i in range(1, T):
        if c.iloc[i] >= c.iloc[pk]:
            if c.iloc[lo] / c.iloc[pk] - 1 <= -.10: ep.append((pk, lo))
            pk = lo = i
        elif c.iloc[i] < c.iloc[lo]: lo = i
    if c.iloc[lo] / c.iloc[pk] - 1 <= -.10: ep.append((pk, lo))
    cu = lambda s, a, b: float(np.prod(1 + s.reindex(dt[:T]).fillna(0).iloc[a + 1:b + 1]) - 1); print('\n四、大盤跌 ≥10% 各段（高點→低點）：大盤、等權、T2、T1、定版；持股比例 高點當天→前半平均→後半平均；持股比例×等權')
    for a, b in ep:
        if dt[a] < pd.Timestamp('2005-03-01'): continue
        h = (a + b) // 2; print(f'{dt[a].date()}→{dt[b].date()}（{b - a} 日）大盤 {cu(m, a, b):.0%} 等權 {cu(ew, a, b):.0%}｜T2 {cu(m2, a, b):+.0%} T1 {cu(m1, a, b):+.0%} 定版 {cu(mb, a, b):+.0%}｜T2 持股 {e2.iloc[a]:.0%}→{e2.iloc[a:h + 1].mean():.0%}→{e2.iloc[h:b + 1].mean():.0%}、T1 {e1.iloc[a]:.0%}→{e1.iloc[a:h + 1].mean():.0%}→{e1.iloc[h:b + 1].mean():.0%}｜只有持股比例 {cu(ec.shift(1) * ew, a, b):+.0%}')
    # 五、定版自己最深回撤段與日報酬拆解
    print('\n五、定版（路徑平均）自己最深 5 段')
    for s, (a, b) in SG.items():
        z = mb.loc[a:b]; w = (1 + z).cumprod(); g = (w == w.cummax()).cumsum(); q = (w / w.cummax() - 1).groupby(g).agg(['min', 'idxmin']).nsmallest(5, 'min')
        for v, l in q.itertuples(index=False): p = w.loc[:l].idxmax(); i, j = dt.get_loc(p), dt.get_loc(l); print(f'{s} {p.date()}→{l.date()} 定版 {v:.1%}、T2 {cu(m2, i, j):+.1%}、T1 {cu(m1, i, j):+.1%}、大盤 {cu(m, i, j):+.1%}、等權 {cu(ew, i, j):+.1%}、持股 {ec.iloc[i:j + 1].mean():.0%}')
    print('\n六、日報酬拆解：下跌日（大盤 ≤ −1%）與市場分段'); 
    for s, (a, b) in SG.items():
        k = (m.loc[a:b] <= -.01); z, x_, ee = mb.reindex(m.index).loc[a:b], ec.shift(1).loc[a:b], ew.loc[a:b]; ab = m.shift(1).loc[a:b]
        print(s, f'大跌日 {k.sum()} 天：大盤 {m.loc[a:b][k].mean():+.2%}、等權 {ee[k].mean():+.2%}、定版 {z[k].mean():+.2%}；當時持股 {x_[k].mean():.0%}（平常 {x_[~k].mean():.0%}）→ 持股比例×等權 {(x_ * ee)[k].mean():+.2%}、選股等其餘 {(z - x_ * ee)[k].mean():+.2%}；T2／T1 日相關 {m2.reindex(m.index).loc[a:b].corr(m1.reindex(m.index).loc[a:b]):.2f}；年化波動 大盤 {m.loc[a:b].std() * 252 ** .5:.0%} 定版 {z.std() * 252 ** .5:.0%}')
    from collections import Counter
    for k in ('T2', 'T1'): c_ = Counter(w for p in range(NP) for w in R[(k, p)][2]); n = sum(c_.values()); print(k, '出場原因（全期）', {a: f'{b / n:.0%}' for a, b in c_.most_common()})

    print('\n七、「只剩選股」版為什麼仍跌得少：持股比例、對等權的 beta（漲日／跌日）、每單位持股的波動、大跌日')
    AT = np.asarray(SIM['T2'].ATRP); inU = [np.nanmedian(np.where(U[t], AT[t], np.nan)) for t in range(250, T, 5)]; print('一般股票 ATR% 中位（全期）', f'{np.nanmedian(inU):.2%}')
    for k in ('T2', 'T2無閘門', 'T2無閘門無停損（抱20日）', 'T1', 'T1全無'):
        q, e = pd.concat(P(k), axis=1).fillna(0).mean(axis=1).reindex(m.index).fillna(0), ex(k).shift(1).fillna(0)
        for sn, (a, b) in SG.items():
            z = pd.concat([x.reindex(m.index).fillna(0).loc[a:b] / y.shift(1).reindex(m.index).loc[a:b].where(lambda v: v > .3) for x, y in zip(P(k)[:20], X(k)[:20])], axis=1); w = ew.loc[a:b]; pu = z.mean(axis=1); up, dn = w > 0, w < 0; bt = lambda g: float((pu[g] * w[g]).sum() / (w[g] ** 2)[pu[g].notna()].sum()); bd = m.loc[a:b] <= -.01
            print(f'{k} {sn}：持股比例 {e.loc[a:b].mean():.0%}（大跌日 {e.loc[a:b][bd].mean():.0%}）；每單位持股對等權 漲日 {bt(up):.2f}、跌日 {bt(dn):.2f}；大跌日每單位持股 {pu[bd].mean():+.2%}（等權 {w[bd].mean():+.2%}、大盤 {m.loc[a:b][bd].mean():+.2%}）')
    print('進場時 ATR% 中位：', {k: f"{np.nanmedian([AT[dt.get_loc(q[1]) - 1, list(SIM[k].codes).index(q[0])] for q in SIM[k].path(0, end=T)[1] if q[1] >= pd.Timestamp('2016-01-01')]):.2%}" for k in ('T2', 'T1')}, '同期一般股票', f'{np.nanmedian(inU[-440:]):.2%}')
    for a, b in ep:
        if dt[a] >= pd.Timestamp('2016-01-01'): print(f'{dt[a].date()}→{dt[b].date()} 大盤 {cu(m, a, b):.0%}：' + '、'.join(f'{k} {cu(pd.concat(P(k), axis=1).fillna(0).mean(axis=1), a, b):+.0%}' for k in ('T2', 'T2無閘門', 'T2無閘門無停損（抱20日）', 'T1', 'T1無IAKF', 'T1全無')))
