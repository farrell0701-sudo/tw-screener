# M-261：V4.1 產業過濾對產業標籤的敏感性（v1.1.1，修正模式，下市 A）。描述性，不計 L 試驗。
# 執行：PYTHONPATH=lab/tools/pqshim python lab/core/run.py M-261（先跑 M-260：判準用到其標準差）
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'kit')); sys.path.insert(0, str(LAB / 'core'))
from data import Base, sig_for
import engine, rank, evalu as E

NP = 100; SEG = ('2005–15', '2016–20', '2021–26')


def main():
    B = Base(); M = B.P['meta']; cur = M['industry'].copy()
    old = pd.read_parquet(LAB / 'cache' / 'panel_v11' / 'meta.parquet').set_index('security_key')['industry']
    LAB_ = {'(a) v1.1.1 現況標籤': cur,
            '(b) v1.1 現況標籤': pd.Series([old.get(k, v) for k, v in zip(M['security_key'], cur)], index=M.index),
            '(c) ind_pk（fl_small.py）': M['ind_pk'].copy(),
            '(d) 不做產業過濾': cur}
    SX, SV = engine.load_spec('x1'), engine.load_spec('v41'); segs = {k: E.SEGS[k] for k in SEG}
    res = {}; cand = {}
    for nm, lab in LAB_.items():
        M['industry'] = lab.values
        sv = SV if not nm.startswith('(d)') else dict(SV, signals=dict(SV['signals'], rules={**SV['signals']['rules'], 'v_ind': False}))
        sx = SX if not nm.startswith('(d)') else dict(SX, signals=dict(SX['signals'], rules={**SX['signals']['rules'], 'v_ind': False}))
        force = not nm.startswith('(d)')
        ox = rank.RankSim(sx, B, force_signals=force).run(NP); ov = rank.RankSim(sv, B, force_signals=force).run(NP)
        mp = [rank.mix_series([ox['paths'][i], ov['paths'][i]], [0.6, 0.4]) for i in range(NP)]
        res[nm] = dict(v=E.seg_table(ov['paths'], segs), m=E.seg_table(mp, segs), vm=ov['mean'], mm=E.path_mean(mp))
        if not nm.startswith('(d)'):
            rk = np.asarray(sig_for(B, SV['signals']['rules'])['RKV']); cand[nm] = ~np.isnan(rk)
    M['industry'] = cur.values
    a = list(LAB_)[0]
    L = ['# M-261 V4.1 產業過濾 × 產業標籤\n', '| 版本 | ' + ' | '.join(f'V4.1 {s}' for s in SEG) + ' | ' + ' | '.join(f'合併 {s}' for s in SEG) + ' | P(V4.1 > (a)) | P(合併 > (a)) |', '|' + '---|' * 9]
    for nm, r in res.items():
        pv = '' if nm == a else f"{E.boot_p(r['vm'], res[a]['vm']):.2f}"; pm = '' if nm == a else f"{E.boot_p(r['mm'], res[a]['mm']):.2f}"
        L.append(f'| {nm} | ' + ' | '.join(f"{r['v'].loc[s, 'Calmar']:.2f}" for s in SEG) + ' | ' + ' | '.join(f"{r['m'].loc[s, 'Calmar']:.2f}" for s in SEG) + f' | {pv} | {pm} |')
    # 候選重疊率（每日 RKV 候選集合的 Jaccard，取全期平均）
    ks = list(cand); L.append('\n每日 V4.1 候選重疊率（Jaccard，全期日平均）：')
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            A_, B_ = cand[ks[i]], cand[ks[j]]; u = (A_ | B_).sum(1); x = (A_ & B_).sum(1); ok = u > 0
            L.append(f'- {ks[i]} vs {ks[j]}：{np.mean(x[ok] / u[ok]):.1%}')
    sd = json.loads((LAB / 'cache' / 'M260_sd.json').read_text(encoding='utf-8'))
    tri = list(res)[:3]; frag = []
    for s in ('2016–20', '2021–26'):
        rg = max(res[k]['v'].loc[s, 'Calmar'] for k in tri) - min(res[k]['v'].loc[s, 'Calmar'] for k in tri)
        thr = max(0.20, 2 * sd[f'V4.1 {s}']); frag.append(rg > thr); L.append(f'\n{s}：(a)(b)(c) V4.1 全距 {rg:.2f}，門檻 {thr:.2f}')
    v = '脆弱' if any(frag) else '穩健'
    L.append(f'\n**判準：產業過濾對標籤{v}**' + ('（下一步建議登記 L：時點產業分類或拿掉產業過濾）' if v == '脆弱' else '（L-163 的 V4.1 差異歸為雜訊）'))
    return dict(summary='\n'.join(L), headline=f'產業過濾對標籤{v}', n_variants=0)
