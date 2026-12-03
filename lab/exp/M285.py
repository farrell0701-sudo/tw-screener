# M-285：X、X60+V40 大跌期間的大盤與全市場同期走勢。描述性。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank, evalu as E
import L171, M263, M264, M266
from L165 import SEEDS, NP, END


def main():
    B = Base(); S = L171.XFix(B); d = pd.DatetimeIndex(B.dates)
    XP = [S.path(p, ('all', 10, 1.0), 'E1', sb)[0] for sb in SEEDS for p in range(NP)]
    VP, X1P, BM = [], [], []
    rv = rank.RankSim(engine.load_spec('v41'), B); r1 = rank.RankSim(engine.load_spec('x1'), B)
    mix = rank.MixSim(engine.load_spec('small_combo'), B)
    for sb in SEEDS:
        VP += [p.loc[:END] for p in rv.run(NP, seed_base=sb, end=S.TEND)['paths']]
        X1P += [p.loc[:END] for p in r1.run(NP, seed_base=sb, end=S.TEND)['paths']]
        BM += [p.loc[:END] for p in mix.run(NP, seed_base=sb, end=S.TEND)['paths']]
    MP = [rank.mix_series([a, b], [0.6, 0.4]) for a, b in zip(XP, VP)]
    xm, vm, x1m, bm, mm = (E.path_mean(z) for z in (XP, VP, X1P, BM, MP))
    R = M266.daily_returns(B); _, U, _ = M264.sig_arrays(B)
    with np.errstate(all='ignore'):
        ew = pd.Series(np.nanmean(R, 1), index=d)
        Ru = np.where(np.asarray(U, bool), R, np.nan); uw = pd.Series(np.nanmean(Ru, 1), index=d)
    tr = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), float), index=d)
    s2 = pd.Series(np.asarray(B.get('BEAR_BULLLINE'), bool), index=d).shift(1).fillna(False)
    cum = lambda s, w: (1 + s.loc[w].iloc[1:].fillna(0)).prod() - 1

    def beta(s, w):
        a = pd.concat([s.loc[w], tr.loc[w]], axis=1).dropna().iloc[1:]
        return a.iloc[:, 0].cov(a.iloc[:, 1]) / a.iloc[:, 1].var() if len(a) > 5 else np.nan

    L = ['# M-285：大跌期間的大盤與全市場同期走勢（路徑平均淨值；到 2024-12-31）\n']
    for nm, ser in (('X 單獨', xm), ('X 60%＋V4.1 40%', mm)):
        L.append(f'\n## {nm} 最大 6 段回撤\n')
        L.append('| 前高 → 谷底（交易日） | 本策略 | 加權報酬指數 | 全市場等權 | 股池 U 等權 | X | V4.1 | X1 | 新基準 | beta X／X1／V4.1 | 多空點空頭天數（前高日） |')
        L.append('|---|---|---|---|---|---|---|---|---|---|---|')
        for e in sorted(M263.episodes(ser.loc[:END]), key=lambda e: e['depth'])[:6]:
            w = slice(e['peak'], e['trough']); n = len(ser.loc[w]) - 1
            L.append(f"| {e['peak']:%Y-%m-%d} → {e['trough']:%Y-%m-%d}（{n}） | {e['depth']:.1%} | {cum(tr,w):+.1%} | {cum(ew,w):+.1%} | {cum(uw,w):+.1%} | {cum(xm,w):+.1%} | {cum(vm,w):+.1%} | {cum(x1m,w):+.1%} | {cum(bm,w):+.1%} | "
                     f"{beta(xm,w):.2f}／{beta(x1m,w):.2f}／{beta(vm,w):.2f} | {s2.loc[w].iloc[1:].mean():.0%}（{'空' if s2.loc[e['peak']] else '多'}） |")
    D = xm.loc['2005':END].index
    L.append('\n## 全期 beta（對加權報酬指數，2005–2024 日報酬）\n')
    L.append(' ｜ '.join(f'{k} {beta(v, slice(D[0], D[-1])):.2f}' for k, v in (('X', xm), ('V4.1', vm), ('X1', x1m), ('X60＋V40', mm), ('新基準', bm), ('全市場等權', ew), ('U 等權', uw))))
    head = '見表：X 大跌段與大盤、全市場等權同期走勢'
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head)


if __name__ == '__main__':
    print(main()['summary'])
