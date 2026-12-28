"""O-206：SNR「新鮮線」——價格碰到新鮮的支撐壓力，反彈是否比舊線、比隨便畫的線更好？（使用者 2026-12-28 選定；畫法來自 AKFX 影片）
【執行前覆盤，寫於看任何結果之前】
查舊：登記簿沒測過這種畫法；M-468B（股票壓力區突破）、O-204／O-205（小時 K 反做、突破回測）相近但不同。
資料：TX 全日盤 2017-05-15～2020-12-31（探索；2021 年起不讀）。另用 2011～2016 日盤當「另一段資料是否重現」（O-201 已看過這段的別種規則，非全新）。
畫線（照影片）：紅 K 接黑 K＝壓力、黑 K 接紅 K＝支撐；線在第一根的收盤價；第二根收完才生效；第二根收盤須在線的正確一側。平盤 K 不算。
狀態：最高價碰到壓力（支撐用最低價）＝測試；前一根沒碰、這根碰＝一次新測試；**第一次碰＝新鮮**，第 2、3 次＝舊線，第 4 次以上＝很舊。
  收盤越過線＝突破，之後第一次回來碰＝翻轉線（SBR／RBS），方向相反。翻轉後不再追蹤（不做左肩）。
進場：A 碰到就反向（掛在線上，跳空用開盤價）；B 等該根收完、收盤沒越過線（影片的「拒絕」）才以收盤價反向。
週期：小時 K（主）、日 K（夜盤＋日盤合成一天；次要）。
量尺（主）：停利＝停損＝R，每筆毛報酬與勝率；R＝小時 2×前 95 根平均振幅、日 1×前 20 日平均振幅；1 分鐘 K 判先後，同分鐘算停損，進場那一分鐘只算停損不算停利。最長抱 95 根小時 K／20 日。輔助：之後 5 根、19 根（日 K 為 1、5 根）報酬。
對照（隨便畫的線）：每條真線配一條假線——前後 95 根（日 K 20 根）內隨機一根、同方向、同距離（用當時振幅換算）、那根不是同類的變色 K；之後的碰線、突破、出場規則完全相同；重複 300 次。
格數（事前列完）：2 週期 × 4 狀態 × 2 進場＝16 格；新鮮線再依「隔多久才回來」分 4 組（影片說越久反應越大）× 小時 K × 2 進場＝8；可交易檢查（一次一口、扣成本）4 格。共 28 個數字組，不挑最好的。
【判準】「新鮮線有用」要小時 K 的 A、B 至少一種同時滿足：①每筆毛報酬勝過 ≥97.5% 的假線（兩種進場各一次，折半）②高於舊線（第 2、3 次）③前後半段對假線的差都 >0 ④2011～2016 對假線的差 >0。
  可交易（使用者標準）：淨夏普 >1.5、與 X1＋SP 相關 <0.40、X1＋SP 最差 10% 週平均 >0。
已知陷阱：線很多（約一半的 K 棒會變色）→ 同時碰到多條線，事件互相重疊，用週區塊抽樣給範圍；假線常落在真線旁邊 → 差距會被低估一些；掛單碰到就成交偏樂觀（真假同樣待遇）。
事前預期：新鮮線勝過假線 10%～15%；新鮮比舊線好 35%；「越久反應越大」20%；淨夏普全部 <0.5（90%）。"""
import numpy as np, pandas as pd, ctypes, subprocess, sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[2]; TW = Path('/home/claude/tw-data/staged'); CD = LAB / 'cache/snr'; CD.mkdir(parents=True, exist_ok=True)
SRC = r'''
#include <math.h>
/* 價格乘 s 後一律當「壓力」處理：碰＝高點>=線、反向＝做空（鏡像後往下賺） */
typedef const double cd; typedef const int ci;
static int out1(cd*mo,cd*mh,cd*ml,cd*mc,int s,int dir,int i0,double p,double R,int i1,int skipself,double*g){
  /* dir：在鏡像座標的部位方向（-1 往下賺、+1 往上賺）。回傳出場分鐘 */
  for(int i=i0+(skipself?1:0);i<=i1;i++){
    double hi=s>0?mh[i]:-ml[i], lo=s>0?ml[i]:-mh[i], op=s*mo[i], P=s*p; int same=(i==i0);
    double up=dir>0?hi-P:P-lo, dn=dir>0?P-lo:hi-P, og=dir*(op-P);
    if(dn>=p*R){ double q=-R; if(!same&&og/p<q) q=og/p; *g=q; return i; }
    if(!same&&up>=p*R){ double q=R; if(og/p>q) q=og/p; *g=q; return i; }
  }
  *g=dir*s*(mc[i1]-p)/p; return i1;
}
int events(int nl,ci*lt,ci*ls,cd*lp,int n,cd*H,cd*L,cd*C,cd*atr,ci*bs,ci*be,cd*mo,cd*mh,cd*ml,cd*mc,double kR,int hold,int h1,int h2,int maxev,int*oi,double*od){
  int m=0;
  for(int k=0;k<nl;k++){
    int s=ls[k]; double X=s*lp[k]; int cnt=0,prev=0,broke=0;
    for(int t=lt[k]+1;t<n-hold-1;t++){
      double hi=s>0?H[t]:-L[t], lo=s>0?L[t]:-H[t], c=s*C[t]; int hit=broke?(lo<=X):(hi>=X);
      if(hit&&!prev){
        cnt++; int kind=broke?100:cnt, dir=broke?1:-1; double R=kR*atr[t-1];
        if(R>0&&m+2<=maxev){
          int i=bs[t]; for(;i<be[t];i++){ double a=s>0?mh[i]:-ml[i], b=s>0?ml[i]:-mh[i]; if(broke?(b<=X):(a>=X)) break; }
          double op=s*mo[i], f=broke?(op<X?op:X):(op>X?op:X), p=s*f, g; int x=out1(mo,mh,ml,mc,s,dir,i,p,R,be[t+hold],0,&g);
          int*o=oi+m*8; double*d=od+m*5; o[0]=k;o[1]=kind;o[2]=0;o[3]=t;o[4]=i;o[5]=x;o[6]=dir*s;o[7]=t-lt[k]; d[0]=p;d[1]=R;d[2]=g;d[3]=dir*s*(C[t+h1]/p-1);d[4]=dir*s*(C[t+h2]/p-1); m++;
          if(broke?(c>=X):(c<=X)){
            p=C[t]; x=out1(mo,mh,ml,mc,s,dir,be[t],p,R,be[t+hold],1,&g);
            o=oi+m*8; d=od+m*5; o[0]=k;o[1]=kind;o[2]=1;o[3]=t;o[4]=be[t];o[5]=x;o[6]=dir*s;o[7]=t-lt[k]; d[0]=p;d[1]=R;d[2]=g;d[3]=dir*s*(C[t+h1]/p-1);d[4]=dir*s*(C[t+h2]/p-1); m++; }
        }
        if(broke) break;
      }
      prev=hit;
      if(!broke&&c>X){ broke=1; prev=0; }
    }
  }
  return m;
}
'''
(CD / 'snr.c').write_text(SRC); subprocess.run(['gcc', '-O3', '-march=native', '-shared', '-fPIC', '-o', str(CD / 'snr.so'), str(CD / 'snr.c'), '-lm'], check=True)
lib = ctypes.CDLL(str(CD / 'snr.so')); dp = np.ctypeslib.ndpointer(np.float64, flags='C'); ip = np.ctypeslib.ndpointer(np.int32, flags='C'); I, F8 = ctypes.c_int, ctypes.c_double
lib.events.argtypes = [I, ip, ip, dp, I, dp, dp, dp, dp, ip, ip, dp, dp, dp, dp, F8, I, I, I, I, ip, dp]; lib.events.restype = I
s_ = pd.read_parquet(TW / 'TaiwanFuturesFinalSettlementPrice/all.parquet'); s_ = s_[(s_.futures_id == 'TX') & s_.contract_month.astype(str).str.fullmatch(r'\d{6}')]; EX = {str(m): pd.Timestamp(str(d)[:10]) for m, d in zip(s_.contract_month, s_.date)}
def load(y0, y1, start, end, sess):
    x = pd.concat([pd.read_parquet(TW / f'TaiwanFuturesTX1min/{y}.parquet') for y in range(y0, y1 + 1)]); x = x[(x.trade_date <= end) & (x.trade_date >= start) & x.session.isin(sess)]; assert x.ts.max() <= pd.Timestamp(end) + pd.Timedelta(hours=13, minutes=46)
    x['exp'] = x.contract_date.map(EX); assert x.exp.notna().all(); h = x[x.exp > x.trade_date].groupby('trade_date').exp.min(); u = x[x.exp == x.trade_date.map(h)].sort_values('ts').reset_index(drop=True)
    days = pd.DatetimeIndex(sorted(u.trade_date.unique())); last = x.sort_values('ts').groupby(['trade_date', 'contract_date']).close.last(); hc = u.groupby('trade_date').contract_date.first(); F = {days[0]: 1.}
    for a, b in zip(days[:-1], days[1:]): F[b] = F[a] * (last[(a, hc[a])] / last[(a, hc[b])] if hc[a] != hc[b] else 1.)
    f = u.trade_date.map(F).to_numpy(float); mi = u.ts.dt.hour * 60 + u.ts.dt.minute; ng = (u.session == 'night').to_numpy(); b = np.where(ng, ((mi - 900) % 1440) // 60, 14 + np.minimum((mi - 525) // 60, 4)); M = [np.ascontiguousarray(u[k].to_numpy(float) * f) for k in ('open', 'high', 'low', 'close')]
    td = u.trade_date.to_numpy(); key = {'H': td.astype('datetime64[D]').astype(np.int64) * 100 + b, 'D': td.astype('datetime64[D]').astype(np.int64)}; o = dict(M=M, f=f, td=td, days=days, raw=u.close.to_numpy(float), ts=u.ts.to_numpy())
    for q, k in key.items():
        st = np.r_[0, np.nonzero(np.diff(k))[0] + 1].astype(np.int32); en = np.r_[st[1:] - 1, len(k) - 1].astype(np.int32); H = np.maximum.reduceat(M[1], st); L = np.minimum.reduceat(M[2], st); C = M[3][en]; O = M[0][st]; w_ = 95 if q == 'H' else 20
        atr = np.nan_to_num(pd.Series((H - L) / C).rolling(w_).mean().to_numpy(), nan=0.); o[q] = dict(O=O.copy(), H=H, L=L, C=C.copy(), bs=st, be=en, atr=np.ascontiguousarray(atr), kR=2. if q == 'H' else 1., hold=95 if q == 'H' else 20, h=(5, 19) if q == 'H' else (1, 5), win=w_)
    return o
def levels(b):
    O, C = b['O'], b['C']; up, dn = C > O, C < O; t = np.arange(1, len(C)); r = t[(up[t - 1] & dn[t] & (C[t] < C[t - 1]))]; s = t[(dn[t - 1] & up[t] & (C[t] > C[t - 1]))]; t_ = np.r_[r, s]; d = np.r_[np.ones(len(r)), -np.ones(len(s))]; o = np.argsort(t_, kind='stable'); t_, d = t_[o], d[o]; ok = (t_ > b['win']) & (t_ < len(C) - b['hold'] - 2); t_, d = t_[ok], d[ok]; return t_.astype(np.int32), d.astype(np.int32), C[t_ - 1].copy()
def fake(b, lv, rng):
    t, s, p = lv; C, A = b['C'], b['atr']; n = len(C); flip = {1: set(t[s == 1].tolist()), -1: set(t[s == -1].tolist())}; bad = np.zeros((2, n), bool); bad[0, t[s == 1]] = True; bad[1, t[s == -1]] = True; j = np.zeros(len(t), int); todo = np.arange(len(t))
    for _ in range(60):
        j[todo] = np.clip(t[todo] + rng.integers(-b['win'], b['win'] + 1, len(todo)), b['win'] + 1, n - b['hold'] - 3); todo = todo[bad[(s[todo] < 0).astype(int), j[todo]]]
        if not len(todo): break
    dist = s * (p / C[t] - 1) * A[j] / A[t]; o = np.argsort(j, kind='stable'); return j[o].astype(np.int32), s[o], (C[j] * (1 + s * dist))[o]
def ev(x, b, lv):
    t, s, p = lv; mx = 60 * len(t) + 1000; oi = np.zeros((mx, 8), np.int32); od = np.zeros((mx, 5)); m = lib.events(len(t), t, s, np.ascontiguousarray(p), len(b['C']), b['H'], b['L'], b['C'], b['atr'], b['bs'], b['be'], *x['M'], b['kR'], b['hold'], *b['h'], mx, oi, od); assert m < mx - 2
    return oi[:m], od[:m] * np.array([1, 100, 100, 100, 100.])
KIND = {'新鮮（第1次）': lambda k: k == 1, '舊（第2、3次）': lambda k: (k == 2) | (k == 3), '很舊（≥4次）': lambda k: (k >= 4) & (k < 100), '翻轉線第1次': lambda k: k == 100}; AGE = {'隔1～5根': (1, 5), '隔6～19根': (6, 19), '隔20～95根': (20, 95), '隔>95根': (96, 10**9)}
def table(x, q, nrep=300, seed=206, ages=False):
    b = x[q]; lv = levels(b); oi, od = ev(x, b, lv); rng = np.random.default_rng(seed); n = len(b['C']); wk = pd.Series(x['td'][b['be']]).dt.to_period('W').astype(str); wc = pd.factorize(wk)[0]; W = wc.max() + 1; half = n // 2
    cells = [(k, m, None) for k in KIND for m in (0, 1)] + ([('新鮮（第1次）', m, a) for a in AGE for m in (0, 1)] if ages else []); sel = lambda oi, c: KIND[c[0]](oi[:, 1]) & (oi[:, 2] == c[1]) & (True if c[2] is None else (oi[:, 7] >= AGE[c[2]][0]) & (oi[:, 7] <= AGE[c[2]][1]))
    Z = {c: [] for c in cells}; WS = {c: np.zeros((W, 2)) for c in cells}; HF = {c: np.zeros((2, 2)) for c in cells}
    for _ in range(nrep):
        fi, fd = ev(x, b, fake(b, lv, rng))
        for c in cells:
            z = sel(fi, c); g = fd[z, 2]; Z[c].append((g.mean(), (g > 0).mean() * 100, fd[z, 3].mean(), fd[z, 4].mean(), z.sum()) if z.any() else (np.nan,) * 5); w_ = wc[fi[z, 3]]; WS[c][:, 0] += np.bincount(w_, g, W); WS[c][:, 1] += np.bincount(w_, minlength=W); h_ = (fi[z, 3] >= half).astype(int); HF[c][:, 0] += np.bincount(h_, g, 2); HF[c][:, 1] += np.bincount(h_, minlength=2)
    rows = []; br = np.random.default_rng(7); ix = br.integers(0, W, (2000, W))
    for c in cells:
        z = sel(oi, c); g = od[z, 2]; f = np.array(Z[c]); w_ = wc[oi[z, 3]]; a = np.c_[np.bincount(w_, g, W), np.bincount(w_, minlength=W)]; A = a[ix].sum(1); Bq = WS[c][ix].sum(1); d = A[:, 0] / A[:, 1] - Bq[:, 0] / Bq[:, 1]; h_ = (oi[z, 3] >= half).astype(int); hr = np.bincount(h_, g, 2) / np.bincount(h_, minlength=2); hf_ = HF[c][:, 0] / HF[c][:, 1]
        rows.append(dict(狀態=c[0] if c[2] is None else '新鮮 ' + c[2], 進場='AB'[c[1]], 筆=int(z.sum()), 假線筆=f[:, 4].mean(), 勝率=(g > 0).mean() * 100, 假線勝率=f[:, 1].mean(), 每筆毛=g.mean(), 假線=f[:, 0].mean(), 差=g.mean() - f[:, 0].mean(), 差95=f'{np.nanquantile(d, .025):+.3f}～{np.nanquantile(d, .975):+.3f}', 勝過假線=(f[:, 0] < g.mean()).mean() * 100, 前半差=hr[0] - hf_[0], 後半差=hr[1] - hf_[1], 短=od[z, 3].mean(), 短假=f[:, 2].mean(), 長=od[z, 4].mean(), 長假=f[:, 3].mean()))
    return pd.DataFrame(rows), (oi, od, lv)
if __name__ == '__main__':
    pd.set_option('display.width', 300); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.max_columns', 40)
    X1 = load(2017, 2020, '2017-05-15', '2020-12-31', ('day', 'night')); X0 = load(2011, 2016, '2011-01-01', '2016-12-31', ('day',)); KP = {}
    for nm, x in (('探索 2017-05～2020 全日盤', X1), ('重現 2011～2016 日盤', X0)):
        for q in 'HD':
            T_, e = table(x, q, ages=q == 'H'); KP[nm[:2], q] = (T_, e); b = x[q]; print(f"\n【{nm}｜{'小時 K' if q == 'H' else '日 K'}】K 棒 {len(b['C'])}、線 {len(e[2][0])}（{len(e[2][0]) / len(b['C']):.0%} 的 K 棒產生一條）、R 中位 {np.median(e[1][:, 1]):.2f}%"); print(T_.round(3).to_string(index=False))
    # 可交易檢查：新鮮線、一次一口
    print('\n【可交易檢查：新鮮線、一次一口、扣成本；2017-05～2020】'); D = X1['days']; td = X1['td']; B = pd.read_pickle(LAB / 'cache/x1sp_daily.pkl')['組合'].reindex(D).fillna(0).to_numpy(); wkd = pd.Series(D).dt.to_period('W').astype(str).to_numpy(); w = lambda v: pd.Series(np.log1p(v)).groupby(wkd).sum(); bw = w(B); worst = bw <= bw.quantile(.1); sh = lambda v: v.mean() / v.std() * 246 ** .5; eq = lambda v: np.cumprod(1 + v); mdd = lambda v: (eq(v) / np.maximum.accumulate(np.r_[1, eq(v)])[1:] - 1).min(); mc = X1['M'][3]; roll = np.r_[0, np.abs(np.diff(X1['f'])) > 1e-12].cumsum(); from scipy.stats import skew; R_ = []
    for q in 'HD':
        oi, od, _ = KP['探索', q][1]
        for m in (0, 1):
            z = np.nonzero((oi[:, 1] == 1) & (oi[:, 2] == m))[0]; z = z[np.argsort(oi[z, 4], kind='stable')]; nxt = -1; dv = np.zeros(len(mc)); r = []
            for k in z:
                i, xx, s = oi[k, 4], oi[k, 5], oi[k, 6]
                if i <= nxt: continue
                p, g = od[k, 0], od[k, 2] / 100; c = 2 * (1.8 / X1['raw'][i] + 2e-5) * (1 + roll[xx] - roll[i]); path = np.r_[0, s * (mc[i:xx] / p - 1), g]; dv[i:xx + 1] += np.diff(path); dv[xx] -= c; r.append(g - c); nxt = xx
            v = pd.Series(dv).groupby(td).sum().reindex(D).fillna(0).to_numpy(); r = np.array(r) * 100; R_.append(dict(週期=q, 進場='AB'[m], 筆=len(r), 淨勝率=(r > 0).mean() * 100, 每筆淨=r.mean(), 淨夏普=sh(v), 年化=(eq(v)[-1] ** (246 / len(v)) - 1) * 100, 回撤=mdd(v) * 100, 偏態=skew(r), 相關=np.corrcoef(v, B)[0, 1], 最差週=np.expm1(w(v)[worst]).mean() * 100))
    print(pd.DataFrame(R_).round(3).to_string(index=False))
    oi, od, lv = KP['探索', 'H'][1]; b = X1['H']
    for k in np.nonzero(oi[:, 1] == 1)[0][[1000, 4001]]:
        l = oi[k, 0]; t0 = lv[0][l]; t = oi[k, 3]; f = X1['f'][b['be'][t]]; r_ = lambda v: round(float(v / f), 1); print('抽查', '壓力' if lv[1][l] > 0 else '支撐', '線', r_(lv[2][l]), '第一根', X1['ts'][b['bs'][t0 - 1]], r_(b['O'][t0 - 1]), r_(b['C'][t0 - 1]), '第二根', r_(b['O'][t0]), r_(b['C'][t0]), '｜碰', X1['ts'][oi[k, 4]], 'AB'[oi[k, 2]], '該根高低收', r_(b['H'][t]), r_(b['L'][t]), r_(b['C'][t]), '進', r_(od[k, 0]), f'R {od[k, 1]:.2f}%', '出', X1['ts'][oi[k, 5]], f'{od[k, 2]:+.2f}%')
