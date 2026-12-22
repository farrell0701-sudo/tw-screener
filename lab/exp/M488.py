# M-488：近高檔數的 10 日變化 × 水準。判準見 registry_M.md M-488。資料與目標沿用 M487。
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M487
warnings.filterwarnings('ignore')
pp, P0 = M487.pp, M487.P0; CI = 98.3


def main():
    M487.main(); X = M487.main.ctx; F = M487.main.full; d, idx, mi, mdd, ex, BI, Cf, um = (X[k] for k in ('d', 'idx', 'mi', 'mdd', 'ex', 'BI', 'Cf', 'um')); D = d[idx]; per = {'2005–15': ex, '2016–24': ~ex}
    crash_ = mdd <= -.10; y08 = np.asarray(D.year == 2008); bear = np.asarray((D >= '2007-08-01') & (D <= '2009-03-31'))
    fw = lambda h: np.array([mi[min(t + 1 + h, len(mi) - 1)] / mi[t + 1] - 1 for t in idx]); M5, M60 = fw(5), fw(60)
    W = np.full(len(idx), np.nan)                          # 動能贏 − 輸，之後 20 日
    for k, t in enumerate(idx):
        if t < 252: continue
        j = np.nonzero(um[t] & (Cf[t - 252] > 0))[0]; mo = Cf[t - 21, j] / Cf[t - 252, j] - 1; r = Cf[t + 21, j] / Cf[t + 1, j] - 1; ok = np.isfinite(mo) & np.isfinite(r); mo, r = mo[ok], r[ok]
        if len(mo) > 100: a, b = np.quantile(mo, [.1, .9]); W[k] = r[mo >= b].mean() - r[mo <= a].mean()
    CR = np.zeros(len(idx), bool)
    for v in per.values(): CR |= v & (W <= np.nanquantile(W[v], .10))
    out = ['# M-488：近高檔數的變化（水準 × 10 日變化）\n', '@@']; J = []; R0 = []
    dif = lambda y, a, b: (np.nanmean(y[a]) - np.nanmean(y[b])) if a.sum() >= 20 and b.sum() >= 20 else np.nan
    def ci(y, a, b): z = [np.nanmean(y[i][a[i]]) - np.nanmean(y[i][b[i]]) for i in BI if a[i].any() and b[i].any()]; return np.nanpercentile(z, [(100 - CI) / 2, 100 - (100 - CI) / 2])
    main.state = {}
    for pn, f in F.items():
        cnt, sz, TG, q = f['cnt'], f['sz'], f['TG'], f['q']; mk = TG['大盤']
        S = np.where(sz >= 10, cnt / np.maximum(sz, 1), 0.0); L = pd.Series(S).rolling(250, min_periods=200).rank(pct=True).to_numpy(); dl = np.r_[np.full(10, np.nan), S[10:] - S[:-10]]
        last = np.full(len(S), np.nan); z = np.nan
        for t in range(len(S)): z = 0 if L[t] >= .8 else z + 1; last[t] = z
        l, x, ag = L[idx], dl[idx], last[idx]; lo, hi = l <= .2, l >= .8; mid = ~lo & ~hi & np.isfinite(l); up, dn = x > 0, x <= 0
        # 2008 影響
        for n, k in (('全部', np.ones(len(idx), bool)), ('排除 2008 年', ~y08), ('排除 2007-08～2009-03', ~bear)):
            a, b = (q == 0) & ex & k, (q == 4) & ex & k; R0.append({'股池': pn, '2005–15': n, '檔數最少 1/5': f'{P0(crash_[a].mean())}（{a.sum()} 天）', '檔數最多 1/5': f'{P0(crash_[b].mean())}（{b.sum()} 天）', '倍數': f'{crash_[a].mean() / max(crash_[b].mean(), 1e-9):.1f}'})
        G = [('低檔・續降', lo & dn), ('低檔・回升', lo & up), ('中間・下降', mid & dn), ('中間・上升', mid & up), ('高檔・下降', hi & dn), ('高檔・上升', hi & up)]
        out += [f'\n## {pn}', f'占比 10 日變化標準差 {np.nanstd(x) * 100:.1f} 點；水準與變化相關 {pd.Series(l).corr(pd.Series(x)):.2f}']
        for k, v in per.items():
            out += [f'\n**水準 × 10 日變化，{k}（無條件大盤 {pp(mk[v].mean())}）**\n', pd.DataFrame([{'狀態': n, '天數': int((g & v).sum())} | {a: pp(np.nanmean(y[g & v])) if (g & v).sum() >= 20 else '—' for a, y in TG.items()} | {'大盤5日': pp(np.nanmean(M5[g & v])), '大盤60日': pp(np.nanmean(M60[g & v])), '60日跌≥10%': P0(crash_[g & v].mean()), '動能崩盤': P0(CR[g & v].mean()), '動能贏−輸': pp(np.nanmean(W[g & v]))} for n, g in G]).to_markdown(index=False)]
        e = np.nanquantile(x[ex], [.2, .4, .6, .8]); dq = np.where(np.isfinite(x), np.searchsorted(e, x), -1)
        out += ['\n**10 日變化五分位（Q1 減少最多）**\n', pd.DataFrame([{'組': f'Q{i + 1}'} | {f'{a} {k}': pp(np.nanmean(y[(dq == i) & v])) for k, v in per.items() for a, y in TG.items()} for i in range(5)]).to_markdown(index=False)]
        md = np.nanmedian(ag[lo]); out += [f'\n**低檔日依「離上次高檔多久」（中位 {md:.0f} 個交易日）**\n', pd.DataFrame([{'期間': k, '分組': n, '天數': int((g & v).sum()), '大盤': pp(np.nanmean(mk[g & v])), '整體股池': pp(np.nanmean(TG['整體股池'][g & v])), '60日跌≥10%': P0(crash_[g & v].mean())} for k, v in per.items() for n, g in (('短', lo & (ag <= md)), ('長', lo & (ag > md)))]).to_markdown(index=False)]
        ev = []
        hi10 = pd.Series(np.nan_to_num(L) >= .8).rolling(10).max().to_numpy() > 0
        for n, c in (('低檔轉升', (L <= .2) & (dl > 0) & (np.r_[np.nan, dl[:-1]] <= 0)), ('高檔轉降', hi10 & (dl < 0) & (np.r_[np.nan, dl[:-1]] >= 0))):
            T0 = []; 
            for i, t in enumerate(idx):
                if c[t] and (not T0 or i - T0[-1] > 20): T0.append(i)
            T0 = np.array(T0)
            for k, v in per.items(): a = T0[v[T0]]; ev.append({'事件': n, '期間': k, '次數': len(a), '大盤5日': pp(M5[a].mean()), '大盤20日': pp(mk[a].mean()), '大盤60日': pp(M60[a].mean()), '20日勝率': P0((mk[a] > 0).mean()), '整體股池20日': pp(np.nanmean(TG['整體股池'][a])), '60日跌≥10%': P0(crash_[a].mean())})
        out += ['\n**即時事件（冷卻 20 日）**\n', pd.DataFrame(ev).to_markdown(index=False)]
        a1 = {k: dif(mk, (dq == 4) & v, (dq == 0) & v) for k, v in per.items()}; c1 = ci(mk, dq == 4, dq == 0); v1 = list(a1.values()); j1 = v1[0] * v1[1] > 0 and min(map(abs, v1)) >= .01 and c1[0] * c1[1] > 0
        a2 = [dif(mk, lo & up & v, lo & dn & v) for v in per.values()]; c2 = ci(mk, lo & up, lo & dn); j2 = min(a2) >= .01 and c2[0] > 0; a2x = dif(mk, lo & up & ex & ~y08, lo & dn & ex & ~y08)
        a3 = [dif(mk, hi & v, mid & v) for v in per.values()]; c3 = ci(mk, hi, mid); j3 = max(a3) <= -.005 and c3[1] < 0
        a4 = [(CR[hi & v].mean(), CR[~hi & v].mean()) for v in per.values()]; j4 = all(a >= 1.5 * b for a, b in a4); ok = lambda b: '✓' if b else '✗'
        J.append({'股池': pn, '1 變化（Q5−Q1）': f'{pp(v1[0])}／{pp(v1[1])}，區間 {pp(c1[0])}～{pp(c1[1])} {ok(j1)}', '2 低檔回升−續降': f'{pp(a2[0])}／{pp(a2[1])}，區間 {pp(c2[0])}～{pp(c2[1])} {ok(j2)}（排除 2008：{pp(a2x)}）', '3 高檔−中間': f'{pp(a3[0])}／{pp(a3[1])}，區間 {pp(c3[0])}～{pp(c3[1])} {ok(j3)}',
                  '4 動能崩盤（高檔 vs 其他）': '／'.join(f'{P0(a)} vs {P0(b)}' for a, b in a4) + f' {ok(j4)}'}); main.state[pn] = dict(l=l, x=x, lo=lo, up=up, hi=hi, mid=mid, mk=mk)
    out[1] = pd.DataFrame(J).to_markdown(index=False) + '\n\n## 60 日內跌 ≥10% 的比例：是不是 2008 造成的\n\n' + pd.DataFrame(R0).to_markdown(index=False)
    main.D, main.ex, main.idx = D, ex, idx
    return dict(summary='\n'.join(out) + '\n', n_variants=0, headline='變化／低檔回升／高檔偏弱／動能崩盤：' + '；'.join(j['股池'] + ' ' + ''.join('✓' if '✓' in j[k] else '✗' for k in list(j)[1:]) for j in J))


if __name__ == '__main__':
    print(main()['summary'])
