"""Add natural day-to-day variation to the normal events of CERT r4.2 / r5.2. Recorded malicious events are never changed.
Applied to every employee on every day without using the incident labels. Levels:
 0 as released | 1 daily CV 0.10, no extra count noise | 2 daily CV 0.25 | 3 daily CV 0.50 | 4 daily CV 0.50 plus harmless
 multi-day episodes for about 30% of employees. Levels 2-4 also have Poisson count noise."""
import numpy as np, pandas as pd
CH=['logon','device','file','http','email']; N=['n_'+c for c in CH]; M=['mal_'+c for c in CH]; KEYS=['day','user','pc','work']
CV={0:0.,1:.1,2:.25,3:.5,4:.5}; RHO=.5
def vary(g,level,seed):
    """g: user-day-host-period edges with n_* (all events) and mal_* (malicious part). Returns the same layout."""
    g=g.sort_values(KEYS).reset_index(drop=True)
    if level==0: return g[KEYS+N].copy()
    rng=np.random.default_rng([seed,level]); normal=(g[N].to_numpy()-g[M].to_numpy()).astype(float); assert (normal>=0).all()
    ud=g[['user','day']].drop_duplicates().sort_values(['user','day']).reset_index(drop=True)
    row=pd.MultiIndex.from_frame(ud).get_indexer(pd.MultiIndex.from_frame(g[['user','day']])); first=np.r_[True,ud.user.to_numpy()[1:]!=ud.user.to_numpy()[:-1]]
    # AR(1) log-normal factors: half the variance shared by all activity types, half separate
    z=rng.standard_normal((len(ud),6)); e=z.copy()
    for t in range(1,len(ud)): e[t]=z[t] if first[t] else RHO*e[t-1]+np.sqrt(1-RHO**2)*z[t]
    s=np.sqrt(np.log1p(CV[level]**2)); f=np.exp(s*(e[:,:1]+e[:,1:])/np.sqrt(2)-s*s/2)
    v=normal*f[row]; new=(np.floor(v+rng.random(v.shape)) if level==1 else rng.poisson(v)).astype(np.int64)
    if level==4:
        origin=g.day.min(); last=g.day.max(); tot=normal.sum(1); base=pd.DataFrame(normal,columns=N).groupby(g.user.to_numpy()).sum()/pd.Series(ud.user).value_counts().reindex(sorted(ud.user.unique())).to_numpy()[:,None]
        main=pd.Series(np.arange(len(g)),index=row).groupby(level=0).agg(lambda i:i.to_numpy()[np.argmax(tot[i.to_numpy()]+1e-3*g.work.to_numpy()[i.to_numpy()])]).to_numpy()
        where={u:k.to_numpy() for u,k in ud.groupby('user').groups.items()}
        for u in base.index:
            for _ in range(rng.poisson(.35)):
                a=rng.integers(origin,last+1); b=a+rng.integers(10,41); kind=rng.choice(['device','web','email']); k=where[u]; k=k[(ud.day.to_numpy()[k]>=a)&(ud.day.to_numpy()[k]<b)]
                k=k[rng.random(len(k))<.7]; i=main[k]
                if not len(i): continue
                if kind=='device': new[i,1]+=2*rng.integers(1,6,len(i)); new[i,2]+=rng.poisson(5,len(i))
                if kind=='web': new[i,3]+=rng.poisson(max(5,base.loc[u,'n_http'])*rng.uniform(.3,1.5),len(i))
                if kind=='email': new[i,4]+=rng.poisson(max(2,base.loc[u,'n_email'])*rng.uniform(.3,1.5),len(i))
    new[:,0]=np.maximum(new[:,0],normal[:,0]>0)            # a present employee still logs on
    total=np.bincount(row,(new+g[M].to_numpy()).sum(1),len(ud)); keep=total[row]==0; new[keep]=normal[keep]   # no employee-day disappears
    out=g[KEYS].copy(); out[N]=new+g[M].to_numpy(); return out[out[N].sum(1)>0].reset_index(drop=True)
