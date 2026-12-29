"""Metrics and two-level bootstrap for the revision experiments. Import only."""
import numpy as np,pandas as pd
MAINX='S1_slow_poisoning'
def rk(d,s,kind='n',):
    g=pd.Series(s).groupby(d); r=g.rank(method='average').to_numpy(); n=g.transform('size').to_numpy(); return r/n if kind=='n' else (r-1)/n
def sup(q,c=.5/600): return -np.log(np.clip(1-q+c,1e-9,1))
def top(d,u,s,k=20):
    o=np.lexsort((np.arange(len(s)),-s,d)); dd=d[o]; st=np.flatnonzero(np.r_[True,dd[1:]!=dd[:-1]]); pos=np.arange(len(s))-np.repeat(st,np.diff(np.r_[st,len(s)])); f=np.zeros(len(s),bool); f[o]=pos<k; return f
def truth(z,c,T,A):
    d,u=z['day'].astype(int),z['user'].astype(str); t=T[T.cohort==c]; a=A[A.cohort==c]; y=pd.MultiIndex.from_arrays([d,u]).isin(pd.MultiIndex.from_arrays([t.day,t.user]))
    kind=pd.Series(u).map(a.set_index('user').type).fillna('none').to_numpy(); start=pd.Series(u).map(a[a.type=='B1_role_change'].set_index('user').start_day).fillna(10**6).to_numpy(); return d,pd.factorize(u,sort=True)[0],y,kind,d>=start
def ap(y,s,w=None):
    """Average precision of tied scores with optional row weights; the same value as scikit-learn."""
    v,q=np.unique(-s,return_inverse=True); w=np.ones(len(y)) if w is None else w; tp=np.bincount(q[y],w[y],len(v)); al=np.bincount(q,w,len(v)).cumsum(); return (tp*tp.cumsum()/np.maximum(al,1e-9)).sum()/tp.sum()
def work(d,u,y,kind,rc,s,k=20):
    """Workload measures on the main insiders. Slow-poisoning insiders' days are left out of true and false counts, as in the locked test."""
    f=top(d,u,s,k); m=kind!=MAINX; days=len(np.unique(d)); hit=f&y&m; fa=f&~y&m; h=pd.DataFrame(dict(u=u[y&m],t=kind[y&m],h=f[y&m],d=d[y&m])); share=h.groupby('u').h.mean(); reached=share>0
    first=h[h.h].groupby('u').d.min()-h.groupby('u').d.min().reindex(share.index[reached]); others=len(np.unique(u[fa]))
    return dict(share=100*share.mean(),reached=int(reached.sum()),n=len(share),precision=100*hit.sum()/(hit.sum()+fa.sum()),recall=100*hit.sum()/(y&m).sum(),false_day=fa.sum()/days,role=int((f&rc).sum()),per_insider=(hit.sum()+fa.sum())/max(1,reached.sum()),other_people=others,first=first.tolist(),slow=100*pd.Series(f[y&~m]).groupby(u[y&~m]).mean().mean() if (y&~m).any() else np.nan)
def boot_ap(data,names,B=1000,seed=1):
    """data: list of cohorts (y, employee code, {name: score}). Resamples cohorts, then employees inside each. Returns B x len(names) of cohort-mean AP."""
    from multiprocessing import Pool
    with Pool(4) as p: X=np.array(p.starmap(_one,[(c,names,B,seed+i,len(data)) for i,c in enumerate(data)]))   # cohort x B x name
    r=np.random.default_rng(seed); j=r.integers(0,len(data),(B,len(data))); k=r.integers(0,B,(B,len(data))); return X[j,k].mean(1)
def _one(c,names,B,seed,_):
    y,e,S=c; r=np.random.default_rng(seed); n=e.max()+1; q=[]
    for m in names: v,i=np.unique(-S[m],return_inverse=True); q.append((i.astype('int32'),len(v),i[y]))
    out=np.zeros((B,len(names)),'float32'); ey=e[y]
    for b in range(B):
        w=np.bincount(r.integers(0,n,n),minlength=n).astype('float32'); wr=w[e]; wy=w[ey]
        for a,(i,k,iy) in enumerate(q): tp=np.bincount(iy,wy,k); al=np.bincount(i,wr,k).cumsum(); out[b,a]=(tp*tp.cumsum()/np.maximum(al,1e-9)).sum()/max(tp.sum(),1e-9)
    return out
def boot_mean(D,B=10000,seed=1):
    """D: series indexed by (cohort, employee). Cohorts, then employees. Mean with a 99% interval."""
    r=np.random.default_rng(seed); L=[v.to_numpy(float) for _,v in D.groupby(level=0)]; M=np.array([[a[r.integers(0,len(a),len(a))].mean() for a in L] for _ in range(B)]); j=r.integers(0,len(L),(B,len(L))); b=np.take_along_axis(M,j,1).mean(1); return float(np.mean([a.mean() for a in L])),*np.percentile(b,[.5,99.5])
