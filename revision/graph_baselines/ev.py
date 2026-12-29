"""Graph representation against MSGL and ATHITD on set 2. python ev.py [cohorts]"""
import sys; sys.path.insert(0,'/mnt/project-files/thesis/article_C/revision'); from evalc import *; from extra import boot_fast,T,A; import os
C=range(1,9); G='/root/gb/'
def load(c):
    z=dict(np.load(f'/root/rc/s2/r{c}.npz')); d,u,y,kind,rc=truth(z,c-1,T,A); m=kind!=MAINX; S=lambda v:sup(rk(d,v)); V=S(z['V']); Q={}
    X={'Graph':(z['Graph|P'],z['Graph|A']),'Counts':(z['Counts|P'],z['Counts|A'])}
    for n in('msgl','athitd'):
        for e in(5,20):
            f=f'{G}{n}_{c}_{e}.npz'
            if os.path.exists(f): q=np.load(f); assert (q['day']==z['day']).all() and (q['user'].astype(str)==z['user'].astype(str)).all(); X[f'{n}{e}']=(q['P'],q['A'])
    for n,(p,a) in X.items(): Q[n+'|P']=S(p); Q[n+'|P+A+V']=S(p)+S(a)+V
    k=y&m; W=[]
    for n,s in Q.items(): w=work(d,u,y,kind,rc,s); w['first']=' '.join(map(str,w['first'])); W.append(w|{'cohort':c,'m':n,'AP':ap(y[m],rk(d,s)[m])}|{'t_'+t:100*pd.Series(top(d,u,s)[k&(kind==t)]).groupby(u[k&(kind==t)]).mean().mean() for t in np.unique(kind[k])})
    fl={n:top(d,u,s) for n,s in Q.items()}; sh=pd.DataFrame({n:100*pd.Series(f[k]).groupby(u[k]).mean() for n,f in fl.items()}).assign(cohort=c); ro=pd.DataFrame({n:pd.Series(f[rc]).groupby(u[rc]).sum() for n,f in fl.items()}).assign(cohort=c)
    return (y[m],pd.factorize(u[m])[0],{n:rk(d,s)[m].astype('float32') for n,s in Q.items() if '20' not in n}),W,sh,ro
if __name__=='__main__':
    L=[load(c) for c in C]; R=pd.DataFrame(sum((l[1] for l in L),[])); R.to_csv('cells.csv',index=False); num=[c for c in R if c not in('first','m','cohort','reached','role')]
    print(R.groupby('m')[num].mean().join(R.groupby('m')[['reached','role']].sum()).round(3).T.to_string()); q=R[R.cohort<=4]; print('cohorts 1-4\n',q.groupby('m')[['AP','share']].mean().join(q.groupby('m')[['reached','role']].sum()).round(3).to_string())
    P=[('Graph|'+s,n+'5|'+s) for s in('P','P+A+V') for n in('msgl','athitd')]+[(n+'5|'+s,'Counts|'+s) for s in('P','P+A+V') for n in('msgl','athitd')]; N=sorted({n for a in P for n in a}); B=boot_fast([l[0] for l in L],N,1000); est=np.array([[ap(l[0][0],l[0][2][n]) for n in N] for l in L]).mean(0); ix=lambda D:D.set_index('cohort',append=True).swaplevel(); SH,RO=(ix(pd.concat([l[k] for l in L])) for k in(2,3)); O=[]
    for a,b in P: i,j=N.index(a),N.index(b); O.append((a,b,est[i]-est[j],*np.percentile(B[:,i]-B[:,j],[.5,99.5]),*boot_mean(SH[a]-SH[b]),*boot_mean(RO[a]-RO[b])))
    O=pd.DataFrame(O,columns='a b AP lo hi share slo shi role rlo rhi'.split()); O.to_csv('contrasts.csv',index=False); print(O.round(4).to_string())
