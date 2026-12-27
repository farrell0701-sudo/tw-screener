"""觀察（資金管理，不改任何選股規則；使用者 2026-12-28：最多忍受跌 40%，目標壓到 20% 以下，並期望夏普、Calmar 都到 2 以上）
【執行前覆盤，寫於看結果之前】
舊紀錄：O-194（投入比例表，只有歷史一次）、O-183／O-184（五種組合比例，事前固定）、M-413（槓桿不改變 Calmar）；沒做過「未來跌破 20% 的機率」。
資料：O-183 的每日路徑（全部代碼、滑價每邊 0.30%、種子 1000 的 100 條、2007-01～2024-11-22）；SP 保留集不看。組合沿用 O-183／O-184 五種，不找最佳比例。其餘資金＝現金、利息 0，每日維持固定比例（近似每月拉回）。
為什麼不能只看歷史最深：那是 18 年裡的「一次」，而且策略是看著這段資料選出來的，未來多半會更差。
方法：把歷史切成連續 60 日一塊（另做 250 日，保留更長的空頭）重抽成未來 3／5／10 年，各 4,000 次；五種組合用同一組抽樣。
  報酬假設：甲 照歷史；乙 平均報酬減半（主要看這個；依據：樣本內、M-294 樣本外 alpha 不顯著）；丙 減到 1/3。只動平均，不動波動。
輸出：各投入比例 跌破 20%／40% 的機率、中位最深、年化中位；「5 年內跌破 20% 機率 ≤10%」所需比例與剩下的年化。
夏普／Calmar：各段實際值；要多高的夏普才能讓 5／18 年 Calmar 中位 ≥2；需要什麼樣的第二報酬來源。
事前預期：X1＋SP 照歷史約投 70～75%、減半約 50～55% 才符合 10%；含定版的組合可投更多；夏普、Calmar 全期都到 2 的組合＝0 個。
已知限制：抽樣假設未來像 2007～2024 打散重排，沒有發生過的崩跌算不到；不是投資建議。"""
import sys, pickle, ctypes, subprocess, tempfile, os
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; CD = LAB / 'cache' / 'o183'; ix_ = pd.read_pickle(LAB / 'cache' / 'x1sp_daily.pkl'); ds = ix_.index; mk = ix_['大盤'].to_numpy(float); Y = np.asarray(ds.year); mo = np.asarray(ds.to_period('M').astype('int64'))
KS = ('X1', 'SP', 'T2', 'T1'); N = {k: np.array([pickle.loads((CD / f'{k}_1000_{p}_30.pkl').read_bytes())[0] for p in range(100)]) for k in KS}; assert N['X1'].shape[1] == len(ds)
st = np.r_[0, np.nonzero(np.diff(mo))[0] + 1, len(mo)]
def mixn(parts, W, cost=.0107):   # 同 O-183：每月第一個交易日拉回、計移轉成本
    W = np.array(W, float); E_ = np.log1p(np.array(parts)); w = W.copy(); o = np.empty(E_.shape[1])
    for u, v in zip(st[:-1], st[1:]): c = .5 * np.abs(w - W).sum() * cost; g = np.exp(np.cumsum(E_[:, u:v], 1)); e = (1 - c) * (W @ g); o[u:v] = np.r_[e[0], e[1:] / e[:-1]] - 1; w = W * g[:, -1]; w /= w.sum()
    return o
W = {'X1 50＋SP 50': (.5, .5, 0, 0), 'X1 50＋定版 50': (.5, 0, .3, .2), '三者各 1/3': (1 / 3, 1 / 3, .2, 1 / 3 * .4), 'SP 50＋定版 50': (0, .5, .3, .2), 'X1 50＋定版 25＋SP 25': (.5, .25, .15, .1), 'X1 單獨': (1, 0, 0, 0), '定版單獨': (0, 0, .6, .4)}
A = {n: np.array([mixn([N[k][i] for k in KS], w) for i in range(100)]) for n, w in W.items()}
def met(r): e = np.cumprod(1 + r); d = (e / np.maximum.accumulate(np.r_[1, e])[1:] - 1).min(); a = e[-1] ** (252 / len(r)) - 1; return a, d, r.std() * 252 ** .5, r.mean() / r.std() * 252 ** .5, a / -d
print('一、實際（樣本內；100 路徑中位；年化／最大回撤／夏普／Calmar）'); SG = (('2007–15', Y <= 2015), ('2016–20', (Y > 2015) & (Y <= 2020)), ('2021–24', Y > 2020), ('全期', Y > 0))
for n, a in list(A.items()) + [('大盤', mk[None])]: print(f'  {n}：' + '｜'.join('{} {:.1%}／{:.1%}／{:.2f}／{:.2f}'.format(g, *(np.median([met(r[m]) for r in a], 0)[[0, 1, 3, 4]])) for g, m in SG))
C = r'''
#include <stdint.h>
static uint64_t s; static inline uint64_t nx(){ s^=s<<13; s^=s>>7; s^=s<<17; return s; }
void sim(const double*R,int P,int L,int B,int D,const int*H,int nH,const double*w,int nw,double adj,uint64_t seed,double*mdd,double*eq){
  s=seed; int T=H[nH-1]; double e[64],p[64],m[64];
  for(int d=0;d<D;d++){ const double*r=R+(long)(nx()%P)*L; for(int k=0;k<nw;k++){e[k]=p[k]=1;m[k]=0;} int pos=0,h=0;
    for(int t=0;t<T;t++){ if(t%B==0) pos=nx()%L; double x=r[pos]-adj; if(++pos==L) pos=0;
      for(int k=0;k<nw;k++){ e[k]*=1+w[k]*x; if(e[k]>p[k])p[k]=e[k]; double q=e[k]/p[k]-1; if(q<m[k])m[k]=q; }
      if(t+1==H[h]){ for(int k=0;k<nw;k++){ mdd[((long)d*nH+h)*nw+k]=m[k]; eq[((long)d*nH+h)*nw+k]=e[k]; } h++; } } } }
'''
td = tempfile.mkdtemp(); open(f'{td}/s.c', 'w').write(C); subprocess.run(['gcc', '-O3', '-march=native', '-shared', '-fPIC', '-o', f'{td}/s.so', f'{td}/s.c'], check=True); lib = ctypes.CDLL(f'{td}/s.so')
WG = np.round(np.arange(.2, 1.0001, .05), 2); HZ = np.array([756, 1260, 2520, 4410], np.int32); D_ = 4000
def sim(a, block, keep, seed=20261228):
    a = np.ascontiguousarray(a, float); adj = (1 - keep) * a.mean(); m = np.empty((D_, len(HZ), len(WG))); e = m.copy(); p = lambda v, t: v.ctypes.data_as(ctypes.POINTER(t))
    lib.sim(p(a, ctypes.c_double), a.shape[0], a.shape[1], block, D_, p(HZ, ctypes.c_int), len(HZ), p(WG, ctypes.c_double), len(WG), ctypes.c_double(adj), ctypes.c_uint64(seed), p(m, ctypes.c_double), p(e, ctypes.c_double)); return m, e ** (252 / HZ[None, :, None]) - 1
SC = (('照歷史', 1.), ('報酬減半', .5), ('報酬剩 1/3', 1 / 3)); RES = {(n, b, s): sim(a, b, k) for n, a in A.items() for b in (60, 250) for s, k in SC}
at = lambda w: int(np.argmin(abs(WG - w)))
print('\n二、X1 50＋SP 50：未來 5 年（60 日塊）'); 
for s, _ in SC:
    m, c = RES['X1 50＋SP 50', 60, s]; print(f'  [{s}]'); print(pd.DataFrame([{'投入%': int(round(w * 100)), '年化中位%': np.median(c[:, 1, at(w)]) * 100, '最深中位%': np.median(m[:, 1, at(w)]) * 100, '最差1/20%': np.quantile(m[:, 1, at(w)], .05) * 100, '跌破20%機率': (m[:, 1, at(w)] < -.2).mean() * 100, '跌破30%': (m[:, 1, at(w)] < -.3).mean() * 100, '跌破40%': (m[:, 1, at(w)] < -.4).mean() * 100, '10年跌破20%': (m[:, 2, at(w)] < -.2).mean() * 100, '250日塊 5年跌破20%': (RES['X1 50＋SP 50', 250, s][0][:, 1, at(w)] < -.2).mean() * 100} for w in (1, .9, .8, .7, .6, .5, .4, .3)]).round(1).to_string(index=False))
print('\n三、5 年內跌破 20% 的機率壓到 ≤10%：最多可投入、剩下的年化中位（以 5% 為一格；括號＝10 年標準、250 日塊）')
def need(n, b, s, h, lim=.1): m, c = RES[n, b, s]; p = (m[:, h] < -.2).mean(0); g = np.nonzero(p <= lim)[0]; return (int(round(WG[g[-1]] * 100)), np.median(c[:, h, g[-1]]) * 100) if len(g) else (None, np.nan)
for s, _ in SC:
    print(f'  [{s}]'); 
    for n in A: a, b, c_ = need(n, 60, s, 1), need(n, 60, s, 2), need(n, 250, s, 1); m, c = RES[n, 60, s]; print(f'    {n}：投 {a[0]}%、年化 {a[1]:.1f}%（10 年 {b[0]}%、250 日塊 {c_[0]}%）｜全投時跌破 20%：{(m[:, 1, -1] < -.2).mean():.0%}、跌破 40%：{(m[:, 1, -1] < -.4).mean():.1%}')
print('\n四、投入比例會不會改變夏普、Calmar（X1 50＋SP 50，歷史）'); [print(f'  投 {int(w * 100)}%：' + '年化 {:.1%} 回撤 {:.1%} 波動 {:.1%} 夏普 {:.2f} Calmar {:.2f}'.format(*np.median([met(w * r) for r in A['X1 50＋SP 50']], 0))) for w in (1, .8, .6, .5)]
print('\n五、Calmar 中位（抽樣，全投；3／5／10／17.5 年）與達到 ≥2 的機率')
for s, _ in SC[:2]:
    for n in A: m, c = RES[n, 60, s]; cal = c[:, :, -1] / -m[:, :, -1]; print(f'  [{s}] {n}：' + '｜'.join(f'{np.median(cal[:, h]):.2f}（{(cal[:, h] >= 2).mean():.0%}）' for h in range(4)))
print('\n六、需要多高的夏普，Calmar 中位才 ≥2（用 X1＋SP 的日報酬形狀，只調平均）'); base = A['X1 50＋SP 50']; sr0 = np.median([met(r)[3] for r in base])
for t in (1, 1.5, 1.77, 2, 2.25, 2.5, 3): m, c = sim(base, 60, t / sr0); cal = c[:, :, -1] / -m[:, :, -1]; print(f'  夏普 {t}：3 年 {np.median(cal[:, 0]):.2f}｜5 年 {np.median(cal[:, 1]):.2f}｜10 年 {np.median(cal[:, 2]):.2f}｜17.5 年 {np.median(cal[:, 3]):.2f}')
print('\n七、加一個第二來源（兩者風險各半）後的夏普＝(S1＋S2)÷√(2(1＋相關))'); 
for s1 in (1.9, 1.2, .95): print(f'  現有 {s1}：' + '；'.join(f'新 {s2}、相關 {c}→{(s1 + s2) / (2 * (1 + c)) ** .5:.2f}' for s2, c in ((.5, 0), (1, 0), (1, .3), (1, .5), (1.5, 0))))
M_ = pd.DataFrame({k: pd.Series(N[k].mean(0), ds) for k in KS}); M_['定版'] = .6 * M_.T2 + .4 * M_.T1; M_['大盤'] = mk; G = np.log1p(M_).groupby(ds.to_period('M')).sum(); print('\n月相關\n', G[['X1', 'SP', '定版', '大盤']].corr().round(2).to_string())
print('\n歷史滾動 5 年視窗（每月起點）最大回撤 >20% 的比例（全投）'); [print(f'  {n}：', f'{np.mean([met(r[s:s + 1260])[1] < -.2 for r in a[::10] for s in st[:-1] if s + 1260 <= len(ds)]):.0%}') for n, a in A.items()]
