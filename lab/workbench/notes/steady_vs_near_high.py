import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
wb.plt=None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d=wb._d(); U=wb.universe(min_amt_q=0.2, parity=1); um=wb._mask(U)
st=np.asarray(((wb.f('trend_r2',n=20).shift(1)>=0.8)&(wb.f('up_days',n=10).shift(1)>=6)&(wb.f('pullback',n=20,k=10).shift(1)>=-0.06)).a,bool)
su=np.asarray(((wb.f('ret_z',n=20)>=2.5)&(wb.f('vol_ratio',short=1,long=20)>=2)).a,bool)
dh=np.asarray(wb.f('dist_high',n=250).a); tl=wb.f('tld').a; tlr=pd.DataFrame(np.where(um,tl,np.nan)).rank(axis=1,pct=True).to_numpy()
h=20; X=np.full((d.T,d.N),np.nan); X[:-(h+1)]=d.Ofill[h+1:]; r=np.clip(X/d.C-1,-.6,1.5); m=np.nanmean(np.where(um&np.isfinite(r),r,np.nan),axis=1); e=r-m[:,None]
ti=np.zeros(d.T,bool); ti[(d.dates>='2005-01-01')&(d.dates<='2024-11-24')]=True; ok=um&ti[:,None]&np.isfinite(e)
mon=d.dates.to_period('M')
def cmp(lab,base):
    a=ok&base&st&~su; b=ok&base&~st
    ea=pd.Series(e[a]).groupby(mon[np.nonzero(a)[0]]).mean(); eb=pd.Series(e[b]).groupby(mon[np.nonzero(b)[0]]).mean()
    dd=(ea-eb).dropna()
    print(f'{lab}：勻速 {np.nanmean(e[a]):+.2%}（中位 {np.nanmedian(e[a]):+.2%}，左尾 {np.mean(e[a]<=-.15):.1%}）vs 非勻速 {np.nanmean(e[b]):+.2%}（中位 {np.nanmedian(e[b]):+.2%}，左尾 {np.mean(e[b]<=-.15):.1%}）｜月差 {dd.mean():+.2%} t {dd.mean()/(dd.std()/np.sqrt(len(dd))):.1f}')
cmp('距高 ≤ 5% 內', dh>=-0.05)
cmp('T_ld 前 10% 內', tlr>=0.9)
cmp('距高 5%～15%', (dh<-0.05)&(dh>=-0.15))
