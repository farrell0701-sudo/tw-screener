import sys; sys.path.insert(0,'lab/exp')
from L191 import *
B = Base(); S = engine.load_spec('x_dh5'); out=[]
for K in (None,10):
    sm = CapSim(S,B,K); P=[]; ex=[]
    for p in range(100):
        r,A = sm.path(p,1000,end=str(END.date())); P.append(r)
    m = E.path_mean(P).loc['2005':]
    var=0.26**2/252
    out.append(f"K={K or '∞（基準）'}：DSR 本線 N=70 {E.dsr(m,70,var):.3f}｜血緣 N=143 {E.dsr(m,143,var):.3f}｜全域 N=817 {E.dsr(m,817,var):.3f}；年化 Sharpe {m.mean()/m.std()*252**0.5:.2f}")
    if K: 
        st=pd.DataFrame(sm.stat,columns=['t','n0','n','b']); out.append(f"K=10 目標曝險平均 {(st.n/np.maximum(st.n,10)).mean():.0%}")
    else:
        st=pd.DataFrame(sm.stat,columns=['t','n0','n','b']); out.append(f"基準 目標曝險平均 {(st.n/np.maximum(st.n,10)).mean():.0%}")
print('\n'.join(out))
