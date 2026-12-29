"""Signals and fusion on set 2: correlations, other ways to join, scaling choices; and intervals for the main contrasts. python extra.py corr|boot"""
import sys; from evalc import *; from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
K='/mnt/project-files/thesis/ro2_published/run1/'; T,A=[pd.read_csv(K+f,dtype={'user':str}) for f in('SEALED_malicious_days.csv','SEALED_changed_accounts.csv')]
def corr(c):
    z=dict(np.load(f'/root/rc/s2/r{c}.npz')); d,u,y,kind,rc=truth(z,c-1,T,A); m=kind!=MAINX; o=[]; R={k:rk(d,z['Graph|'+k]) for k in 'PA'}|{'V':rk(d,z['V']),'own':rk(d,z['Personal z'])}
    F=pd.DataFrame(R); n=pd.Series(d).groupby(d).transform('size').to_numpy(); g=F[n>=50].groupby(d[n>=50]); C=g.corr().groupby(level=1).mean()
    for a,b in(('P','A'),('P','V'),('A','V'),('V','own')): o.append(dict(cohort=c,what='corr '+a+b,AP=C.loc[a,b],share=np.nan,role=np.nan))
    P,a,V=(sup(R[k]) for k in 'PAV')
    J={'sum of surprise (used)':P+a+V,'classifier weight 2':2*P+a+V,'autoencoder weight 2':P+2*a+V,'deviation weight 2':P+a+2*V,'highest rank':np.maximum.reduce([R[k] for k in 'PAV'])+1e-6*(P+a+V),'mean rank':R['P']+R['A']+R['V'],'product of ranks':R['P']*R['A']*R['V'],
       'constant 0.05/600':sum(sup(R[k],.05/600) for k in 'PAV'),'constant 5/600':sum(sup(R[k],5/600) for k in 'PAV'),'(rank-1)/n':sum(sup(rk(d,z[k],'m')) for k in('Graph|P','Graph|A','V'))}
    for k,s in J.items():
        for sc in('n','m'):
            if sc=='m' and k!='sum of surprise (used)': continue
            w=work(d,u,y,kind,rc,s); o.append(dict(cohort=c,what=k+(' [scale m]' if sc=='m' else ''),AP=ap(y[m],rk(d,s,sc)[m]),share=w['share'],role=w['role']))
    return o
def load(c):
    z=dict(np.load(f'/root/rc/s2/r{c}.npz')); d,u,y,kind,rc=truth(z,c-1,T,A); m=kind!=MAINX; S=lambda n:sup(rk(d,z[n])); V,Z=S('V'),S('Personal z'); Q={}
    for r in('Counts','Graph','Graph rewired','G rewired learned','G no learned','Full','Graph+H','Graph+C'):
        P,a=S(r+'|P'),S(r+'|A'); Q[r+'|P']=P; Q[r+'|P+A']=P+a; Q[r+'|P+A+V']=P+a+V
    P,a=S('Graph|P'),S('Graph|A'); Q|={'Graph|P+V':P+V,'Graph|A+V':a+V,'Graph|A':a,'Graph|P+A+own':P+a+Z,'Counts+H|P':S('Counts+H|P'),'Counts+C|P':S('Counts+C|P'),'G learned|P+A+V':S('G learned|P')+S('G learned|A')+V,'G learned|P':S('G learned|P')}
    k=y&m; sh,ro={},{}
    for n,s in Q.items(): f=top(d,u,s); sh[n]=100*pd.Series(f[k]).groupby(u[k]).mean(); ro[n]=pd.Series(f[rc]).groupby(u[rc]).sum()
    return (y[m],pd.factorize(u[m])[0],{n:rk(d,s)[m].astype('float32') for n,s in Q.items()}),pd.DataFrame(sh).assign(cohort=c),pd.DataFrame(ro).assign(cohort=c)
def fast(a):
    """Same resampling as evalc._one, with rows sorted once per score."""
    (y,e,S),names,B,seed=a; r=np.random.default_rng(seed); n=e.max()+1; q=[]
    for m in names:
        s=S[m]; o=np.argsort(-s,kind='stable'); t=s[o]; end=np.r_[np.flatnonzero(t[1:]!=t[:-1]),len(t)-1]; p=np.flatnonzero(y[o]); q.append((e[o].astype('int32'),e[o][p],end[np.searchsorted(end,p)],np.searchsorted(p,end[np.searchsorted(end,p)],'right')-1))
    out=np.zeros((B,len(names)))
    for b in range(B):
        w=np.bincount(r.integers(0,n,n),minlength=n).astype('int32')
        for a,(eo,ep,pe,pl) in enumerate(q): c=np.cumsum(w[eo]); wp=w[ep]; tp=np.cumsum(wp); out[b,a]=(wp*tp[pl]/np.maximum(c[pe],1)).sum()/max(tp[-1],1)
    return out
def boot_fast(L,names,B,seed=1):
    with Pool(3) as p: X=np.array(p.map(fast,[(c,names,B,seed+i) for i,c in enumerate(L)],chunksize=1))
    r=np.random.default_rng(seed); j=r.integers(0,len(L),(B,len(L))); k=r.integers(0,B,(B,len(L))); return X[j,k].mean(1)
PAIRS=[('Graph|P','Counts|P'),('Graph|P+A+V','Counts|P+A+V'),('Counts+H|P','Counts|P'),('Counts+C|P','Counts|P'),('Graph+H|P','Graph|P'),('Graph+C|P','Graph|P'),('Graph+H|P+A+V','Graph|P+A+V'),('Graph+C|P+A+V','Graph|P+A+V'),('Full|P+A+V','Graph|P+A+V'),('Graph|P','G rewired learned|P'),('Graph|P+A+V','G rewired learned|P+A+V'),('Graph|P','Graph rewired|P'),('Graph|P+A+V','Graph rewired|P+A+V'),('Graph|P','G no learned|P'),('Graph|P+A+V','G no learned|P+A+V'),('Graph|P+A','Graph|P'),('Graph|P+V','Graph|P'),('Graph|P+A+V','Graph|P+A'),('Graph|P+A+V','Graph|A+V'),('Graph|P+A+V','Graph|P+A+own')]
if __name__=='__main__':
    if sys.argv[1]=='corr':
        with Pool(2) as p: R=pd.DataFrame(sum(p.map(corr,range(1,9)),[]))
        R.to_csv('results/fusion.csv',index=False); print(R.groupby('what',sort=False).agg(AP=('AP','mean'),share=('share','mean'),role=('role','sum')).round(3).to_string())
    else:
        L=[load(c) for c in range(1,9)]; N=sorted({n for q in PAIRS for n in q}); B=boot_fast([l[0] for l in L],N,int(sys.argv[2]) if len(sys.argv)>2 else 1000); est=np.array([[ap(l[0][0],l[0][2][n]) for n in N] for l in L]).mean(0); ix=lambda D:D.set_index('cohort',append=True).swaplevel(); SH,RO=(ix(pd.concat([l[k] for l in L])) for k in(1,2)); O=[]
        for a,b in PAIRS:
            i,j=N.index(a),N.index(b); v=est[i]-est[j],*np.percentile(B[:,i]-B[:,j],[.5,99.5]); O.append((a,b,*v,*boot_mean(SH[a]-SH[b]),*boot_mean(RO[a]-RO[b])))
        O=pd.DataFrame(O,columns='a b AP lo hi share slo shi role rlo rhi'.split()); O.to_csv('results/contrasts_set2.csv',index=False); print(O.round(4).to_string())
