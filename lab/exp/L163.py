# L-163：換資料標籤 v1.1.1（截至 2026-11-13）——重算新基準＋下市 B 檢查（正式下市日）。資料修正，不計試驗。
# 執行：PYTHONPATH=lab/tools/pqshim python lab/core/run.py L-163
import sys, json, pickle
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'kit')); sys.path.insert(0, str(LAB / 'core'))
from data import Base
import engine, rank, evalu as E

NP = 100; SEG = ('2005–15', '2016–20', '2021–26', '2016–26')
OLD = {'2005–15': 0.89, '2016–20': 2.53, '2021–26': 2.59}            # v1.1 新基準（L-113）
OLD_B = {'2005–15': 0.85, '2016–20': 2.67, '2021–26': 2.61}          # L-162 B100%（暫補 3069）
LOG = []
def log(s=''): LOG.append(s); print(s, flush=True)


def run(B, delist):
    SX, SV = engine.load_spec('x1'), engine.load_spec('v41')
    outs = [rank.RankSim(dict(S, delist=delist), B).run(NP) for S in (SX, SV)]
    paths = [rank.mix_series([outs[0]['paths'][i], outs[1]['paths'][i]], [0.6, 0.4]) for i in range(NP)]
    return dict(outs=outs, paths=paths, t=E.seg_table(paths, {k: E.SEGS[k] for k in SEG + ('全期',)}))


def main():
    B = Base(); info = json.loads((LAB / 'cache' / 'panel' / 'info.json').read_text())
    log(f"# L-163 換資料標籤 {info['tag']}（面板 {info['start']}～{info['end']}，{info['T']} 日 × {info['N']} 檔）\n")
    res = {'A': run(B, {'mode': 'A'})}
    for disc in (0.0, 0.5, 1.0): res[f'B{disc:.0%}'] = run(B, {'mode': 'B', 'discount': disc})
    log('| 版本 | ' + ' | '.join(SEG) + ' | 全期回撤 |\n|---|---|---|---|---|---|')
    log('| v1.1 新基準 A（L-113） | ' + ' | '.join(f'{OLD[s]:.2f}' if s in OLD else '' for s in SEG) + ' | −26.4% |')
    for k, r in res.items():
        t = r['t']; log(f'| v1.1.1 {k} | ' + ' | '.join(f"{t.loc[s, 'Calmar']:.2f}" for s in SEG) + f" | {t.loc['全期', '回撤']:.1%} |")
    tA = res['A']['t']
    log('\n新基準 A 年化／回撤／Calmar：' + '；'.join(f"{s} {tA.loc[s, '年化']:.1%}／{tA.loc[s, '回撤']:.1%}／{tA.loc[s, 'Calmar']:.2f}" for s in SEG[:3]))
    dA = {s: tA.loc[s, 'Calmar'] - OLD[s] for s in OLD}; wA = max(abs(v) for v in dA.values())
    log('\n**判準 2（A 對 v1.1 新基準，任一段 > 0.10 → 查來源）**：' + '；'.join(f'{s} {v:+.2f}' for s, v in dA.items()) + f" → {'查來源' if wA > 0.10 else '建議改用 v1.1.1'}")
    tB = res['B100%']['t']; dB = {s: tB.loc[s, 'Calmar'] - tA.loc[s, 'Calmar'] for s in OLD}; wB = max(abs(v) for v in dB.values())
    log('\n**判準 3（B 100% − A，任一段 > 0.1 → 回報）**：' + '；'.join(f'{s} {v:+.2f}' for s, v in dB.items()) + f" → {'需回報' if wB > 0.1 else '維持 A'}")
    # 判準 4＋凍結部位
    rows = [(nm, x[0], x[1], x[2], x[6]) for o, nm in zip(res['B0%']['outs'], ('X1', 'V4.1')) for tr in o['trades'] for x in tr if x[8]]
    log('\n## 凍結部位（B 0%）\n\n| 子策略 | 代碼 | 進場 | 結束 | 原因 | 路徑數 |\n|---|---|---|---|---|---|')
    if rows:
        g = pd.DataFrame(rows, columns=['s', 'c', 'a', 'b', 'w']).groupby(['s', 'c', 'a', 'b', 'w']).size()
        for (s, c, a, b, w), n in g.items(): log(f'| {s} | {c} | {a:%Y-%m-%d} | {b:%Y-%m-%d} | {w} | {n} |')
    # 逐筆：v1.1.1 A 與 v1.1（lab/cache/ref_core_fix_trades.pkl：v1.1 core 修正模式 100 路徑）
    ref = LAB / 'cache' / 'ref_core_fix_trades.pkl'
    if ref.exists():
        R = pickle.load(open(ref, 'rb'))
        for nm, k, o in (('X1', 'X', res['A']['outs'][0]), ('V4.1', 'V', res['A']['outs'][1])):
            same = sum(1 for i in range(NP) if [tuple(x) for x in o['trades'][i]] == [tuple(x) for x in R[k][i]])
            first = []
            for i in range(NP):
                a, b = [tuple(x) for x in R[k][i]], [tuple(x) for x in o['trades'][i]]
                n = next((q for q in range(min(len(a), len(b))) if a[q] != b[q]), None)
                if n is not None: first.append((a[n][2] if a[n][2] < b[n][2] else b[n][2], a[n][0], b[n][0]))
            log(f'\n{nm}：100 路徑中 {same} 條與 v1.1 逐筆相同。')
            if first:
                f = pd.DataFrame(first, columns=['d', 'old', 'new'])
                log(f"  第一筆不同的日期：最早 {f.d.min():%Y-%m-%d}、中位數 {f.d.median():%Y-%m-%d}；最常見的第一筆不同代碼（v1.1／v1.1.1）：{f.old.value_counts().head(3).to_dict()}／{f.new.value_counts().head(3).to_dict()}")
    head = f"v1.1.1 新基準 A " + '/'.join(f"{tA.loc[s, 'Calmar']:.2f}" for s in SEG[:3]) + f"（對 v1.1 最大差 {wA:.2f}）；B−A 最大差 {wB:.2f}"
    series = {f'merge_{k}': E.path_mean(r['paths']) for k, r in res.items() if k in ('A', 'B100%')}
    series |= {'X_A': res['A']['outs'][0]['mean'], 'V_A': res['A']['outs'][1]['mean']}
    return dict(summary='\n'.join(LOG), headline=head, series=series, n_variants=0)
