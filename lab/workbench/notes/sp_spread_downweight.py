# 觀察 O-181（奇數）：SP 近高 高價差股「降權與否」的差異（使用者提問；接 O-180）
# 事前寫定：
#   降權範圍：①只有 >50% ②30～50% 與 >50%；幅度：減半（使用者的 10%→5%），敏感度 不買（0）
#   少掉的錢：a 留現金（使用者版本）b 分給其他檔（總投入不變）——用來分清楚回撤變淺是「現金變多」還是「高價差股本身」
#   三種名單：整份（L-311，1/max(n,10)）、整份等比例（1/max(n,5)）、使用者順序前 5（等比例版）
#   有差＝全期 Calmar 差 ≥0.15 且兩期同號；同一抽籤配對比較
#   資料：奇數、2007～2024-09、排除 2013～2014；與 O-180 同一批；偶數、保留集未看
from pathlib import Path
SRC0_ = (Path(__file__).resolve().parent / 'sp_spread_bins_rank.py').read_text(encoding='utf-8'); exec(SRC0_[:SRC0_.index("print('各段（≥6 檔的月份）")]); exec(SRC0_[SRC0_.index("RD = [A2[i] for i in allm if"):SRC0_.index("def rank_rule")]); POS = {b: i for i, b in enumerate(USER)}
EXP = []
def rule(K, base, hv, f, mode, order):
    def g(q, dr):
        if order: q = q[q.b > 0]
        if not len(q): return {}
        z = q.b.map(POS).to_numpy(float) if order else np.zeros(len(q)); ix = np.argsort(z + dr.random(len(q)) * .5, kind='stable'); ix = ix[:K] if K else ix; j, b = q.j.to_numpy()[ix], q.b.to_numpy()[ix]; w0 = 1 / max(len(ix), base); m = np.where(np.isin(b, hv), f, 1.); w = w0 * m
        if mode == '分給其他' and 0 < m.sum(): w = w * len(ix) * w0 / w.sum()
        EXP.append(w.sum()); return {a: v for a, v in zip(j, w) if v > 0}
    return g
def go(K, base, hv, f, mode, order, m):
    EXP.clear(); Z = [run(rule(K, base, hv, f, mode, order), np.random.default_rng(i)) for i in range(m)]; y = Z[0][1]; return {s_: np.array([met(r[g_]) for r, _ in Z]) for s_, g_ in (('全', y > 0), ('前', y <= 2015), ('後', y > 2015))}, np.mean(EXP), Z
for nm_, K, base, order, m in (('整份名單（L-311，每檔最多 10%）', None, 10, False, 1), ('整份名單（等比例，每檔最多 20%）', None, 5, False, 1), ('使用者順序前 5（每檔 20%）', 5, 5, True, 100)):
    print(f'\n═══ {nm_}'); M0, e0, Z0 = go(K, base, [], 1, '留現金', order, m)
    for lab, hv, f, mode in (('不降權', [], 1, '留現金'), ('>50% 減半，留現金', [6], .5, '留現金'), ('>50% 減半，分給其他', [6], .5, '分給其他'), ('>50% 不買，分給其他', [6], 0, '分給其他'), ('30% 以上減半，留現金', [5, 6], .5, '留現金'), ('30% 以上減半，分給其他', [5, 6], .5, '分給其他'), ('30% 以上不買，分給其他', [5, 6], 0, '分給其他')):
        M, e, Z = go(K, base, hv, f, mode, order, m); d = {s_: np.median(M[s_][:, 2] - M0[s_][:, 2]) for s_ in M}; a = np.median(M['全'], 0); a0 = np.median(M0['全'], 0); ok = abs(d['全']) >= .15 and d['前'] * d['後'] > 0
        print(f'  {lab}：年化 {a[0]:.1%}（{P(a[0] - a0[0])}）、回撤 {a[1]:.1%}（{P(a[1] - a0[1])}）、Calmar {a[2]:.2f}（{d["全"]:+.2f}；{d["前"]:+.2f}／{d["後"]:+.2f}）、平均投入 {e:.0%}{"  ★有差" if ok else ""}')
    if not order:
        r, y = Z0[0]; v = np.cumprod(1 + r); dd = v / np.maximum.accumulate(v) - 1; print('  （不降權 最深回撤到', f'{dd.min():.1%}，{int(y[dd.argmin()])} 年）')
print('\n影響多少：'); q = Q[Q.e.notna()]
for lab, h in (('>50%', q.b == 6), ('30～50%', q.b == 5), ('5～30%', q.b.between(1, 4))): print(f'  {lab}：{h.sum()} 筆（{h.mean():.0%}），出現在 {q.t[h].nunique()}／{q.t.nunique()} 個月；50 日贏股池 {P(q.e[h].mean())}（{P(q.e[h & ~q.late].mean())}／{P(q.e[h & q.late].mean())}）、標準差 {q.e[h].std():.0%}、大跌 {(q.r[h] <= -.2).mean():.0%}、大漲 {(q.r[h] >= .3).mean():.0%}、平均÷標準差 {q.e[h].mean() / q.e[h].std():.2f}')
