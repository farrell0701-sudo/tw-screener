# 第二階段驗收（L-113 補充，2026-11-29）：x1.json、v41.json、small_combo.json 逐筆重現 L-113 新基準。
#   1. 與 lab/core/sim.py（修正模式、100 路徑、同種子）：每條路徑交易紀錄完全相同；平均日報酬最大差 0。
#   2. 與 lab/results/L113/series.npz（float32 存檔）：最大差 < 1e-8。
#   3. 合併版路徑中位數＝CLAUDE.md 第 4 節新基準。
#   4. 下市 B（折扣 0%／50%／100%）也逐筆一致。
# 用法：python lab/kit/test_kit_l113.py [--quick]   （--quick：只跑 10 條路徑、跳過 B）
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Base, LAB
import engine, rank
sys.path.insert(0, str(LAB / 'core'))
import sim, evalu as E

QUICK = '--quick' in sys.argv; NP = 10 if QUICK else 100
BASE = {'2005–15': (0.229, -0.252, 0.89), '2016–20': (0.236, -0.094, 2.53), '2021–26': (0.294, -0.113, 2.59)}   # CLAUDE.md 第 4 節
ok = True
def chk(name, cond, msg):
    global ok; ok &= bool(cond); print(f"{'通過' if cond else '**不通過**'}：{name}｜{msg}", flush=True)


def same_trades(a, b):
    """逐筆比對；報酬與權重要求完全相等（同一套浮點運算）。"""
    if len(a) != len(b): return False, f'筆數 {len(a)} vs {len(b)}'
    for k, (x, y) in enumerate(zip(a, b)):
        if tuple(x) != tuple(y): return False, f'第 {k} 筆不同：{x} vs {y}'
    return True, f'{len(a)} 筆'


def compare(kind, kit, ctx, delist='A'):
    f = sim.runX if kind == 'X' else sim.runV
    bad = []; ntr = 0; dmax = 0.0; core_paths = []
    for i in range(NP):
        r, tr, _ = f(ctx, off=i % 20, seed=1000 + i, delist=delist); core_paths.append(r)
        s, msg = same_trades(kit['trades'][i], tr); ntr += len(tr)
        if not s: bad.append((i, msg))
        dmax = max(dmax, float((kit['paths'][i] - r.reindex(kit['paths'][i].index)).abs().max()), float(len(r) != len(kit['paths'][i])))
    return bad, ntr, dmax, core_paths


t0 = time.time(); B = Base(); ctx = sim.make_ctx('fix', P=B.P, F=B.F, sig='fix')
print(f'載入 {time.time() - t0:.0f} 秒', flush=True)
mx = engine.make_sim('small_combo', B); out = mx.run(NP)
print(f'新引擎（{NP} 路徑 × 2）{time.time() - t0:.0f} 秒', flush=True)

core = {}
for k, part, nm in (('X', 0, 'X1'), ('V', 1, 'V4.1')):
    bad, ntr, dmax, cp = compare(k, out['parts'][part], ctx); core[k] = cp
    chk(f'1. {nm} 逐筆（主 A）', not bad and dmax == 0, f'{NP} 路徑、{ntr} 筆交易、路徑日報酬最大差 {dmax:.1e}' + (f'；首個不同：路徑 {bad[0][0]} {bad[0][1]}' if bad else ''))
cm = [sim.mix(core['X'][i], core['V'][i]) for i in range(NP)]
d = max(float((out['paths'][i] - cm[i]).abs().max()) for i in range(NP))
chk('1. 合併版路徑日報酬', d == 0, f'最大差 {d:.1e}')
means = {'X': out['parts'][0]['mean'], 'V': out['parts'][1]['mean'], 'merge': out['mean']}
dm = max(float((means[k] - E.path_mean(v)).abs().max()) for k, v in (('X', core['X']), ('V', core['V']), ('merge', cm)))
chk('1. 平均日報酬（X1、V4.1、合併）', dm == 0, f'最大差 {dm:.1e}')

if not QUICK:
    z = np.load(LAB / 'results' / 'L113' / 'series.npz', allow_pickle=True)
    Z = pd.DataFrame(z['values'], index=pd.to_datetime(z['dates'], unit='D'), columns=z['names'])
    dz = {k: float((means[k] - Z[f'fix_{k}'].reindex(means[k].index)).abs().max()) for k in means}
    chk('2. 對 L-113 結果檔', max(dz.values()) < 1e-8, '、'.join(f'{k} {v:.1e}' for k, v in dz.items()))
    t = E.seg_table(out['paths'], {k: E.SEGS[k] for k in BASE})
    rows = []; good = True
    for k, (a, dd, c) in BASE.items():
        g = (round(t.loc[k, '年化'], 3), round(t.loc[k, '回撤'], 3), round(t.loc[k, 'Calmar'], 2)) == (a, dd, c); good &= g
        rows.append(f"{k} {t.loc[k, '年化']:.1%}／{t.loc[k, '回撤']:.1%}／{t.loc[k, 'Calmar']:.2f}")
    full = E.met(E.path_mean(out['paths']))  # 只供參考
    chk('3. 新基準表（合併版中位數）', good, '；'.join(rows))
    allp = E.seg_table(out['paths'], {'全期': E.SEGS['全期']}).loc['全期', '回撤']
    print(f'   全期回撤（路徑中位數）{allp:.1%}（CLAUDE.md：−26.4%）', flush=True)

    for disc in (0.0, 0.5, 1.0):
        for k, part, nm in (('X', 0, 'X1'), ('V', 1, 'V4.1')):
            S = dict(mx.subs[part].S, delist={'mode': 'B', 'discount': disc}); kb = rank.RankSim(S, B).run(NP)
            bad, ntr, dmax, _ = compare(k, kb, ctx, delist=('B', disc))
            chk(f'4. {nm} 下市 B 折扣 {disc:.0%}', not bad and dmax == 0, f'{ntr} 筆、最大差 {dmax:.1e}' + (f'；首個不同：路徑 {bad[0][0]} {bad[0][1]}' if bad else ''))

print(f'總耗時 {time.time() - t0:.0f} 秒')
print('驗收：' + ('通過（X1／V4.1／合併版與 L-113 逐筆一致）' if ok else '未通過'))
sys.exit(0 if ok else 1)
