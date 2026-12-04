# M-418：月線上彎強勢股（使用者提出）——股池 P、排序前 10、分項；對照 T_ld 前 20%、X 選股。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from M416 import setup, xsel
from M403 import nw


def main(parity=1, LO='2005-02-01', HI='2015-12-31', tag='M-418', eras=None):
    B, d, fs = setup(); T = len(d); sid = np.asarray(B.sid).astype(str); U, OA = fs.U, fs.OA
    par = np.array([s[-1].isdigit() and int(s[-1]) % 2 == parity for s in sid])
    CA = np.asarray(B.get('CAff'), np.float64); TLD = np.asarray(B.get('TLD'), np.float64)
    C = pd.DataFrame(CA); MA = C.rolling(20).mean().to_numpy(); H250 = C.rolling(250).max().to_numpy()
    G = {k: [] for k in ('B', 'P', 'Top10', 'P其餘', 'X', '近月線1/3', '遠月線1/3', '斜率高1/3', '斜率低1/3')}
    n = {k: [] for k in G}; ov = []; ex = {k: [] for k in G}
    for i in sorted(fs.rd):
        if not (pd.Timestamp(LO) <= d[i] <= pd.Timestamp(HI)) or i + 61 >= T or i < 260: continue
        t = i - 1; c = CA[t]; ma = MA[t]; ma5 = MA[t - 5]
        tl = TLD[t]; uu = U[i] & np.isfinite(tl) & np.isfinite(c); tp = np.full(len(c), np.nan); tp[uu] = pd.Series(tl[uu]).rank(pct=True).to_numpy()
        base = uu & (tp >= 0.8) & (OA[i + 1] > 0)
        with np.errstate(all='ignore'):
            P = base & (c > ma) & (ma > ma5) & (c >= 0.9 * H250[t])
            dist = -np.abs(c / ma - 1); slope = ma / ma5 - 1
        X = {}
        for h in (20, 60):
            o = OA[i + 1 + h].copy(); bad = ~(o > 0); o[bad] = CA[i + 1 + h][bad]
            with np.errstate(all='ignore'): r = o / OA[i + 1] - 1
            ok = U[i] & (OA[i + 1] > 0) & np.isfinite(r); X[h] = r - r[ok].mean()
            if h == 60: p10, p90 = np.percentile(X[60][ok], [10, 90])
        js = np.nonzero(P & par)[0]
        sets = {'B': np.nonzero(base & par)[0], 'P': js, 'X': np.nonzero(xsel(B, fs, i) & par & (OA[i + 1] > 0))[0]}
        if len(js) >= 12:
            sc = pd.Series(dist[js]).rank(pct=True).to_numpy() + pd.Series(slope[js]).rank(pct=True).to_numpy()
            top = np.argsort(-sc)[:10]; mtop = np.zeros(len(js), bool); mtop[top] = True
            sets['Top10'] = js[mtop]; sets['P其餘'] = js[~mtop]
            qd = pd.Series(dist[js]).rank(pct=True).to_numpy(); qs = pd.Series(slope[js]).rank(pct=True).to_numpy()
            sets['近月線1/3'] = js[qd > 2 / 3]; sets['遠月線1/3'] = js[qd <= 1 / 3]; sets['斜率高1/3'] = js[qs > 2 / 3]; sets['斜率低1/3'] = js[qs <= 1 / 3]
        xs = sets['X']; ov.append(np.isin(js, xs).mean() if len(js) else np.nan)
        for k, s in sets.items():
            v20, v60 = X[20][s], X[60][s]; ok = np.isfinite(v60) & np.isfinite(v20)
            if ok.sum() == 0: G[k].append((d[i], np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)); continue
            G[k].append((d[i], v20[ok].mean(), v60[ok].mean(), (v60[ok] < p10).mean(), (v60[ok] > p90).mean(), (v20[ok] > 0).mean(), v60[ok].std()))
            n[k].append(ok.sum()); ex[k] += list(v60[ok])
    D = {k: pd.DataFrame(v, columns=['t', 'x20', 'x60', 'lo', 'hi', 'win', 'sd']).set_index('t') for k, v in G.items()}
    def eff(k):
        s = D[k].x20.dropna(); ir = s.mean() / s.std() * np.sqrt(12) if s.std() > 0 else np.nan
        e = np.array(ex[k]); return ir, np.nanmean(D[k].win), np.nanmean(e) / np.nanstd(e) if len(e) > 1 else np.nan
    L = [f'# {tag}：月線上彎強勢股（{"奇數" if parity else "偶數"}代碼 {LO[:7]}～{HI[:7]}；超額＝減同日 U 平均）\n',
         '| 組 | 平均檔數 | 20 日 | 60 日 | 60 日左尾 | 60 日右尾 | 資訊比率（年化） | 勝率 | 每單位波動超額 |', '|' + '---|' * 9]
    for k in G:
        ir, win, pu = eff(k)
        L.append(f'| {k} | {np.mean(n[k]) if n[k] else 0:.1f} | {D[k].x20.mean():+.2%} | {D[k].x60.mean():+.2%} | {D[k].lo.mean():.1%} | {D[k].hi.mean():.1%} | {ir:.2f} | {win:.0%} | {pu:+.3f} |')
    def cmp(a, b):
        j = D[a].x60.dropna().index.intersection(D[b].x60.dropna().index); return nw(D[a].x60[j] - D[b].x60[j]) + (D[a].lo[j].mean() - D[b].lo[j].mean(),)
    m1, t1, l1 = cmp('P', 'B'); m2, t2, l2 = cmp('Top10', 'P其餘'); m3, t3, l3 = cmp('近月線1/3', '遠月線1/3'); m4, t4, l4 = cmp('斜率高1/3', '斜率低1/3')
    n1 = m1 >= 0.015 and t1 >= 2 and l1 <= 0.01; n2 = m2 >= 0.015 and t2 >= 2 and l2 <= 0.01
    L.append('\n## 判準與分項（60 日，同月配對）\n| 比較 | 差（t） | 左尾差 | 提名 |\n|---|---|---|---|')
    L.append(f'| 股池 P − 基準 B（T_ld 前 20%） | {m1:+.2%}（{t1:.1f}） | {l1:+.1%} | {"✓" if n1 else "—"} |')
    L.append(f'| 前 10 − P 其餘 | {m2:+.2%}（{t2:.1f}） | {l2:+.1%} | {"✓" if n2 else "—"} |')
    L.append(f'| 分項：距月線近 1/3 − 遠 1/3 | {m3:+.2%}（{t3:.1f}） | {l3:+.1%} | （描述） |')
    L.append(f'| 分項：斜率高 1/3 − 低 1/3 | {m4:+.2%}（{t4:.1f}） | {l4:+.1%} | （描述） |')
    if eras:
        for nm_, a_, b_ in eras:
            j = D['P'].x60.dropna().index.intersection(D['B'].x60.dropna().index); j = j[(j >= pd.Timestamp(a_)) & (j <= pd.Timestamp(b_))]
            mm_, tt_ = nw(D['P'].x60[j] - D['B'].x60[j]); L.append(f'| 分期 {nm_}：P − B | {mm_:+.2%}（{tt_:.1f}） | | |')
            if mm_ <= 0: n1 = False
        head_ok = n1
    L.append(f'\nP 與 X 選股重疊（P 成員屬於 X 的比例）：{np.nanmean(ov):.1%}')
    head = '提名：' + '、'.join(k for k, v in (('股池 P', n1), ('前 10 排序', n2)) if v) if (n1 or n2) else '股池與排序都不提名'
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
