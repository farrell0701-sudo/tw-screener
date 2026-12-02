# M-264：L-165 回撤期間其他股票與 T_ld 池的表現、強弱族群；大盤多空點上下的績效分布（描述性；到 2024-12-31）。
# 執行：python lab/core/run.py M-264
import sys, gc
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L165, M263
from L165 import END

OUTD = LAB / 'results' / 'M264'
POST = 40


def sig_arrays(B):
    f = LAB / 'cache' / f'M264_sig_{B.stamp}.npz'
    if f.exists():
        z = np.load(f); return z['Tr'], z['U'], z['pool']
    import signals
    r = signals.compute('fix'); d = r['_dbg']
    assert len(d['cols']) == B.N, '欄位數與面板不符'
    Tr, U, pool = d['Tr'].astype(np.float32), d['U'].astype(bool), d['pool'].astype(bool)
    del r, d; gc.collect()
    np.savez(f, Tr=Tr, U=U, pool=pool); return Tr, U, pool


def grp_ret(R, lab, k):
    """lab：T×N 整數標籤（−1＝非成員），以前一日標籤認定；回傳 T×k 等權日報酬。"""
    T = R.shape[0]; out = np.full((T, k), np.nan)
    for t in range(1, T):
        l = lab[t - 1]; r = R[t]; ok = (l >= 0) & np.isfinite(r)
        if not ok.any(): continue
        s = np.bincount(l[ok], weights=r[ok], minlength=k); c = np.bincount(l[ok], minlength=k)
        with np.errstate(all='ignore'): out[t] = np.where(c > 0, s / c, np.nan)
    return out


def cum(x): x = np.nan_to_num(x); return float(np.prod(1 + x) - 1)


def main():
    B = Base(); S = L165.P1c(B); d = B.dates
    Tr, U, pool = sig_arrays(B)
    CA = np.asarray(B.F['CA'], np.float64); V = np.asarray(B.F['VALID'], bool)
    with np.errstate(all='ignore'):
        R = np.full(CA.shape, np.nan); R[1:] = CA[1:] / CA[:-1] - 1
    R[1:][~(V[1:] & V[:-1])] = np.nan; R = np.clip(R, -0.5, 0.5)
    import signals
    pr = np.nan_to_num(signals.prk(Tr, U), nan=-1)
    amt = np.asarray(B.F['AMT20V'], np.float64); pa = np.nan_to_num(signals.prk(amt, U), nan=-1)
    # 標籤
    Q = np.where(U & (pr > 0), np.minimum((pr * 5 - 1e-9).astype(int), 4), -1)
    A = np.where(U & (pa > 0), np.minimum((pa * 5 - 1e-9).astype(int), 4), -1)
    Rm = np.zeros(U.shape, bool); rd = S.rd
    for k, t in enumerate(rd):
        t1 = rd[k + 1] if k + 1 < len(rd) else len(d) - 1
        Rm[t:t1, S.R[t]] = True
    G = {}
    for nm, m in (('U 全市場', U), ('T_ld 池', pool), ('營收池 R', Rm)):
        G[nm] = grp_ret(R, np.where(m, 0, -1), 1)[:, 0]
    q = grp_ret(R, Q, 5); a = grp_ret(R, A, 5)
    for i in range(5): G[f'Q{i + 1}' + ('（最弱）' if i == 0 else '（最強）' if i == 4 else '')] = q[:, i]
    for i in range(5): G[f'A{i + 1}' + ('（成交額最小）' if i == 0 else '（最大）' if i == 4 else '')] = a[:, i]
    ind = B.P['meta']['industry'].fillna('?').to_numpy(); codes, ii = np.unique(ind, return_inverse=True)
    Ilab = np.where(U, ii[None, :], -1); Ig = grp_ret(R, Ilab, len(codes))
    cnt = np.array([(Ilab == k).sum(1) for k in range(len(codes))]).T
    D = d[(d >= pd.Timestamp('2005-01-03')) & (d <= END)]
    sel = d.isin(D)
    Gd = pd.DataFrame({k: v[sel] for k, v in G.items()}, index=D)
    l165 = M263.load_l165().reindex(D).fillna(0); Gd.insert(0, 'L-165', l165.values)
    trr = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), float), index=d).loc[D]; Gd['加權 TR'] = trr.values
    Ind = pd.DataFrame(Ig[sel], index=D, columns=codes); Cnt = pd.DataFrame(cnt[sel], index=D, columns=codes)
    okind = [c for c in codes if Cnt[c].mean() >= 5 and c != '?']
    s1 = pd.Series(np.asarray(B.get('BELOW200'), bool), index=d).loc[D]
    s2 = pd.Series(np.asarray(B.get('BEAR_BULLLINE'), bool), index=d).loc[D]
    ix = pd.Series(np.asarray(B.get('TAIEX_P'), float), index=d).loc[D]

    # 回撤段（沿用 M-263）
    E = M263.episodes(l165); pos = {t: k for k, t in enumerate(D)}
    for e in E:
        a_, b_ = pos[e['peak']], pos[e['trough']]; bf = s1.values[a_:b_ + 1].mean()
        e['typ'] = '空頭型' if bf >= 0.5 else ('多頭中回檔' if bf < 0.2 else '混合')
        e['a'], e['b'] = a_, b_
    L = ['# M-264：L-165 回撤期間其他股票、T_ld 池與強弱族群；大盤多空點上下的績效分布（2005–2024）\n']
    L.append('群組皆為每日等權、成員以前一日認定；不含成本。L-165 為 3 組種子 × 300 路徑平均。產業為現行分類（非時點，僅觀察）。\n')

    # ---------- A ----------
    def seg_ret(col, e): return cum(Gd[col].values[e['a'] + 1:e['b'] + 1])
    TAB = pd.DataFrame({col: [seg_ret(col, e) for e in E] for col in Gd.columns}, index=[f"{e['peak']:%Y-%m}" for e in E])
    TAB['類型'] = [e['typ'] for e in E]
    L.append('## A. 每段回撤（前高 → 谷底）各群組累積報酬\n')
    cols = list(Gd.columns)
    L.append('| 段 | 類型 | ' + ' | '.join(cols) + ' |'); L.append('|' + '---|' * (len(cols) + 2))
    for nm, rw in TAB.iterrows():
        L.append(f'| {nm} | {rw["類型"]} | ' + ' | '.join(f'{rw[c]:+.1%}' for c in cols) + ' |')
    L.append('\n### 按類型：中位數（贏 L-165 的段數）\n')
    L.append('| 群組 | ' + ' | '.join(f'{t}（{(TAB.類型 == t).sum()} 段）' for t in ('空頭型', '多頭中回檔', '混合')) + ' |'); L.append('|---|---|---|---|')
    J1 = {}
    for c in cols:
        cells = []
        for t in ('空頭型', '多頭中回檔', '混合'):
            g = TAB[TAB.類型 == t]; w = int((g[c] > g['L-165']).sum())
            cells.append(f'{g[c].median():+.1%}（{w}）' if c != 'L-165' else f'{g[c].median():+.1%}')
        L.append(f'| {c} | ' + ' | '.join(cells) + ' |')
    cand = [c for c in cols if c not in ('L-165', '加權 TR')]
    for t in ('空頭型', '多頭中回檔'):
        g = TAB[TAB.類型 == t]; hits = [c for c in cand if g[c].median() - g['L-165'].median() >= 0.05 and (g[c] > g['L-165']).mean() >= 0.7]
        J1[t] = ('有避風港：' + '、'.join(hits)) if hits else '無避風港'
        L.append(f'\n- A1 {t}：**{J1[t]}**')
    g = TAB[TAB.類型 == '多頭中回檔']; q5, q1, um = g['Q5（最強）'].median(), g['Q1（最弱）'].median(), g['U 全市場'].median()
    J2 = '動能股專屬' if (q5 - q1 <= -0.05 and um > -0.03) else ('全面回檔' if um <= -0.05 else '混合')
    L.append(f'- A2 多頭中回檔：Q5 {q5:+.1%}、Q1 {q1:+.1%}（差 {q5 - q1:+.1%}）、U {um:+.1%} → **{J2}**')

    # ---------- B 產業 ----------
    L.append('\n## B. 強弱族群（U 內產業等權）\n')
    PR = {}; PERS = []; QPOST = []
    for e in E:
        a_, b_ = e['a'], e['b']
        rr = pd.Series({c: cum(Ind[c].values[a_ + 1:b_ + 1]) for c in okind}); PR[f"{e['peak']:%Y-%m}"] = rr.rank(pct=True)
        hi = min(b_ + POST, len(D) - 1)
        post = pd.Series({c: cum(Ind[c].values[b_ + 1:hi + 1]) for c in okind})
        PERS.append(spearmanr(rr, post).statistic)
        QPOST.append([cum(Gd[c].values[b_ + 1:hi + 1]) for c in [x for x in cols if x.startswith('Q')]] + [cum(Gd['L-165'].values[b_ + 1:hi + 1])])
    PR = pd.DataFrame(PR)
    J3 = {}
    for t in ('空頭型', '多頭中回檔'):
        ks = [f"{e['peak']:%Y-%m}" for e in E if e['typ'] == t]; P = PR[ks]
        top = (P >= 0.8).sum(1); bot = (P <= 0.2).sum(1); mean = P.mean(1)
        L.append(f'### {t}（{len(ks)} 段；產業 {len(okind)} 個）\n')
        L.append('| 產業 | 進前 20% 次數 | 落後 20% 次數 | 平均百分位 |'); L.append('|---|---|---|---|')
        order = mean.sort_values(ascending=False)
        for c in list(order.index[:6]) + ['…'] + list(order.index[-6:]):
            if c == '…': L.append('| … | | | |'); continue
            L.append(f'| {c} | {top[c]} | {bot[c]} | {mean[c]:.0%} |')
        fixed = [c for c in okind if top[c] >= 0.6 * len(ks)]
        J3[t] = ('有：' + '、'.join(fixed)) if fixed else '無'
        L.append(f'\n- B1 {t}固定強勢族群（≥ 60% 段進前 20%）：**{J3[t]}**\n')
    pers = np.array(PERS); med = np.nanmedian(pers)
    J4 = '抗跌族群隨後領漲' if med > 0.2 and (pers > 0).mean() >= 0.7 else ('抗跌族群隨後落後' if med < -0.2 and (pers < 0).mean() >= 0.7 else '無規律')
    L.append(f'- B2 持續性（段內產業排名 vs 谷底後 {POST} 日產業報酬，Spearman）：中位數 {med:+.2f}，正相關 {int((pers > 0).sum())}／{len(pers)} 段 → **{J4}**')
    L.append('  - 各段：' + '、'.join(f"{e['peak']:%Y-%m} {p:+.2f}" for e, p in zip(E, pers)))
    qn = [x for x in cols if x.startswith('Q')]
    QP = pd.DataFrame(QPOST, columns=qn + ['L-165'], index=[f"{e['peak']:%Y-%m}" for e in E]); QP['類型'] = TAB.類型.values
    L.append(f'\n### 谷底後 {POST} 個交易日：T_ld 五分位與 L-165（中位數）\n')
    L.append('| 類型 | ' + ' | '.join(qn + ['L-165']) + ' |'); L.append('|' + '---|' * (len(qn) + 2))
    for t in ('空頭型', '多頭中回檔', '混合'):
        g = QP[QP.類型 == t]; L.append(f'| {t} | ' + ' | '.join(f'{g[c].median():+.1%}' for c in qn + ['L-165']) + ' |')

    # ---------- C 多空點上下 ----------
    L.append('\n## C. 大盤多空點（S2）上下的績效分布（狀態＝前一日收盤）\n')
    st = s2.shift(1, fill_value=False)
    L.append('| 群組 | 多頭年化 | 空頭年化 | 多頭日勝率 | 空頭日勝率 |'); L.append('|---|---|---|---|---|')
    ann = lambda x: (1 + np.nan_to_num(x)).prod() ** (252 / len(x)) - 1
    AN = {}
    for c in cols:
        x = Gd[c]; AN[c] = (ann(x[~st]), ann(x[st]))
        L.append(f'| {c} | {AN[c][0]:+.1%} | {AN[c][1]:+.1%} | {(x[~st] > 0).mean():.0%} | {(x[st] > 0).mean():.0%} |')
    # 連續區段
    runs = []; v = st.values; i = 0
    while i < len(v):
        j = i
        while j < len(v) and v[j] == v[i]: j += 1
        runs.append(dict(bear=bool(v[i]), n=j - i, s=cum(Gd['L-165'].values[i:j]), m=cum(Gd['加權 TR'].values[i:j]), u=cum(Gd['T_ld 池'].values[i:j])))
        i = j
    RU = pd.DataFrame(runs)
    L.append(f'\n連續同狀態區段：多頭 {int((~RU.bear).sum())} 段、空頭 {int(RU.bear.sum())} 段（平均長度 {RU[~RU.bear].n.mean():.0f}／{RU[RU.bear].n.mean():.0f} 日）。\n')
    L.append('| 區段 | 段數 | L-165 中位數 | L-165 為負比例 | L-165 第 10／90 百分位 | 大盤中位數 | T_ld 池中位數 |'); L.append('|---|---|---|---|---|---|---|')
    for nm, g in (('多頭', RU[~RU.bear]), ('空頭', RU[RU.bear])):
        L.append(f'| {nm} | {len(g)} | {g.s.median():+.1%} | {(g.s < 0).mean():.0%} | {g.s.quantile(.1):+.1%}／{g.s.quantile(.9):+.1%} | {g.m.median():+.1%} | {g.u.median():+.1%} |')
    # 距離分組
    line = (pd.Series(np.asarray(B.get('TAIEX_P'), float), index=d))
    # 重建多空點線值：上個月第一個交易日到當日收盤最高＋最低中點
    px = line; per = px.index.to_period('M'); lv = np.full(len(px), np.nan); pv = px.values
    starts = {p_: np.nonzero(per == p_)[0][0] for p_ in per.unique()}
    for i_ in range(len(px)):
        p0 = per[i_] - 1; s0 = starts.get(p0)
        if s0 is None: continue
        w = pv[s0:i_ + 1]; lv[i_] = (np.nanmax(w) + np.nanmin(w)) / 2
    dist = pd.Series(pv / lv - 1, index=d).loc[D]
    chk = float(((dist < 0) == s2).mean())
    dprev = dist.shift(1)
    bins = pd.qcut(dprev, 10)
    DB = pd.DataFrame({'bin': bins, 'L': Gd['L-165'], 'T': Gd['T_ld 池'], 'U': Gd['U 全市場'], 'M': Gd['加權 TR']}).dropna()
    gb = DB.groupby('bin', observed=True)
    L.append(f'\n### 前一日指數相對多空點的距離（10 等分）→ 當日平均報酬（×252 年化；未複利）\n\n（重建的線與 kit 狀態一致率 {chk:.1%}）\n')
    L.append('| 距離區間 | 天數 | L-165 | T_ld 池 | U 全市場 | 加權 TR |'); L.append('|---|---|---|---|---|---|')
    BT = []
    for k_, g in gb:
        BT.append((k_.left, k_.right, len(g), g.L.mean() * 252, g['T'].mean() * 252, g.U.mean() * 252, g.M.mean() * 252))
        L.append(f'| {k_.left:+.1%} ～ {k_.right:+.1%} | {len(g)} | {g.L.mean() * 252:+.0%} | {g["T"].mean() * 252:+.0%} | {g.U.mean() * 252:+.0%} | {g.M.mean() * 252:+.0%} |')
    BT = pd.DataFrame(BT, columns=['lo', 'hi', 'n', 'L', 'T', 'U', 'M'])
    rho = spearmanr(np.arange(len(BT)), BT.L).statistic
    L.append(f'\n- L-165 次日報酬對距離分組的 Spearman：{rho:+.2f}')

    # ---------- 作圖 ----------
    figs = plots(RU, BT, AN, cols)
    L.append('\n## 圖\n')
    for f_ in figs: L.append(f'![{f_}]({f_})')
    head = f"A1 空頭型{J1['空頭型']}、多頭中回檔{J1['多頭中回檔']}；A2 {J2}；B1 {J3['空頭型']}／{J3['多頭中回檔']}；B2 {J4}"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


def plots(RU, BT, AN, cols):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for f in fm.findSystemFonts():
        if 'NotoSansCJK-Regular' in f: fm.fontManager.addfont(f)
    plt.rcParams.update({'font.family': 'Noto Sans CJK TC', 'axes.unicode_minus': False, 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999',
                         'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666'})
    BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#bbbbbb', '#191919', '#666666'
    OUTD.mkdir(parents=True, exist_ok=True); out = []
    # 圖 1：連續區段報酬分布
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    for k, (col, ttl) in enumerate((('s', 'L-165'), ('m', '加權報酬指數'))):
        x = RU[col].clip(-0.3, 0.6); bins = np.linspace(-0.3, 0.6, 37)
        ax[k].hist(x[~RU.bear], bins=bins, color=BLUE, alpha=0.85, label=f'多頭區段（{(~RU.bear).sum()} 段）', edgecolor='white', linewidth=1)
        ax[k].hist(x[RU.bear], bins=bins, color=ORANGE, alpha=0.75, label=f'空頭區段（{RU.bear.sum()} 段）', edgecolor='white', linewidth=1)
        for b, c in ((False, BLUE), (True, ORANGE)):
            m = RU[RU.bear == b][col].median(); ax[k].axvline(m, color=c, lw=2, ls='--')
            ax[k].text(m, ax[k].get_ylim()[1] * (0.93 if b else 0.83), f' 中位數 {m:+.1%}', color=INK, fontsize=10)
        ax[k].axvline(0, color=INK2, lw=1)
        ax[k].set_title(f'{ttl}：每個多空點區段的累積報酬', color=INK, loc='left'); ax[k].set_xlabel('區段累積報酬（超過 ±範圍者截在邊界）')
        ax[k].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax[k].grid(axis='y', color='#eeeeee')
        ax[k].set_ylabel('段數'); ax[k].legend(frameon=False)
    fig.tight_layout(); fn = 'fig1_區段分布.png'; fig.savefig(OUTD / fn, dpi=130); plt.close(fig); out.append(fn)
    # 圖 2：距離分組
    fig, ax = plt.subplots(figsize=(11, 4.8)); x = np.arange(len(BT)); w = 0.4
    ax.bar(x - w / 2, BT.L, w - 0.04, color=BLUE, label='L-165')
    ax.bar(x + w / 2, BT.M, w - 0.04, color=ORANGE, label='加權報酬指數')
    ax.axhline(0, color=INK2, lw=1)
    lab = [f'{lo:+.1%}～{hi:+.1%}\n{n} 日' for lo, hi, n in zip(BT.lo, BT.hi, BT.n)]
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8.5)
    split = int(np.searchsorted(BT.hi.values, 0)); ax.axvline(split + 0.5 - (BT.lo[split] < 0 < BT.hi[split]) * 0.5, color=GRAY, ls=':', lw=1.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.grid(axis='y', color='#eeeeee')
    ax.set_title('前一日加權指數距多空點的距離（左＝線下、右＝線上）→ 當日平均報酬（×252）', color=INK, loc='left')
    ax.set_ylabel('年化（未複利）'); ax.legend(frameon=False)
    fig.tight_layout(); fn = 'fig2_距離分組.png'; fig.savefig(OUTD / fn, dpi=130); plt.close(fig); out.append(fn)
    # 圖 3：各群組多空年化
    fig, ax = plt.subplots(figsize=(11, 5.2)); names = cols; y = np.arange(len(names)); h = 0.38
    bu = [AN[c][0] for c in names]; be = [AN[c][1] for c in names]
    ax.barh(y - h / 2, bu, h - 0.04, color=BLUE, label='多空點之上（多頭）')
    ax.barh(y + h / 2, be, h - 0.04, color=ORANGE, label='多空點之下（空頭）')
    for yy, v1, v2 in zip(y, bu, be):
        ax.text(v1, yy - h / 2, f' {v1:+.0%}' if v1 >= 0 else f'{v1:+.0%} ', va='center', ha='left' if v1 >= 0 else 'right', fontsize=9, color=INK)
        ax.text(v2, yy + h / 2, f' {v2:+.0%}' if v2 >= 0 else f'{v2:+.0%} ', va='center', ha='left' if v2 >= 0 else 'right', fontsize=9, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.grid(axis='x', color='#eeeeee')
    ax.set_title('各群組在多空點上下的年化報酬（2005–2024，等權、不含成本）', color=INK, loc='left'); ax.legend(frameon=False, loc='lower right')
    fig.tight_layout(); fn = 'fig3_群組多空.png'; fig.savefig(OUTD / fn, dpi=130); plt.close(fig); out.append(fn)
    return out


if __name__ == '__main__':
    print(main()['summary'])
