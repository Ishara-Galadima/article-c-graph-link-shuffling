"""ATBIF score pipeline for Stage 2, with the archived formulas and the r4.2 settings (90 graph epochs, residual bound 1).
Each cohort is fitted on its own days 0-149 without labels, and calibrated on its few confirmed incidents in days 150-174.
`F` allows a fitted pipeline to be applied unchanged to other data; this was rehearsed on r5.2 and rejected (see rehearsal/)."""
import sys,json,os,time,pickle; sys.path[:0]=['../ro3_variation','../ro3_stage1']
import rebuild as B; from rebuild import *
import types
LEVEL=2
def wrg(w,g,fit=None,epochs=0,log=print):
    """fit=None trains the graph model and returns it; otherwise applies the given one."""
    users=sorted(w.user.unique()); hosts=sorted(g.pc.unique()); nu=len(users); nn=nu+len(hosts); o=w.day.min(); um=dict(zip(users,range(nu)))
    gu=g.user.map(um).to_numpy(); gv=g.pc.map(dict(zip(hosts,range(nu,nn)))).to_numpy(); gd=(g.day-o).to_numpy(); c=g[N].to_numpy(float); wk=g.work.to_numpy(); ix=g.groupby([gd,wk]).indices
    if fit is None:
        torch.manual_seed(42); np.random.seed(42); st=[np.log1p(c[(gd<150)&(wk==p)]) for p in (0,1)]; mu=[x.mean(0) for x in st]; sd=[np.maximum(x.std(0),1e-6) for x in st]; m=WRGReconstruction(32,.3); opt=torch.optim.Adam(m.parameters(),lr=.001)
    else: m,mu,sd=fit
    make=lambda d,p:make_graph(gu[ix[d,p]],gv[ix[d,p]],c[ix[d,p]],mu[p],sd[p],nn,nu) if (d,p) in ix else None
    if fit is None:
        G={(d,p):make(d,p) for d in range(150) for p in (0,1)}
        for ep in range(epochs):
            m.train(); state=m.initial_state(nn,'cpu')
            for s in range(0,150,7):
                opt.zero_grad(); L=[]
                for d in range(s,min(s+7,150)):
                    for p in (0,1):
                        if G[d,p] is None: continue
                        y,state[p]=m.periods[p](G[d,p],state[p]); L.append(focal_mse(y,G[d,p].attributes))
                if L: l=torch.stack(L).mean(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
                state=[x.detach() for x in state]
    m.eval(); E=np.zeros((len(w),64),np.float32); state=m.initial_state(nn,'cpu'); wu=w.user.map(um).to_numpy(); byday=w.groupby(w.day-o).indices
    with torch.no_grad():
        for d in range(int((w.day-o).max())+1):
            for p in (0,1):
                q=make(d,p)
                if q is not None: _,state[p]=m.periods[p](q,state[p])
            if d in byday: E[byday[d]]=torch.cat([h[wu[byday[d]]] for h in state],1).numpy()
    return E,(m,mu,sd)
def ae_fit(x,train):
    torch.manual_seed(42); a=torch.from_numpy(x); ids=torch.from_numpy(np.flatnonzero(train)); n=Net(x.shape[1]); o=torch.optim.AdamW(n.parameters(),lr=.001)
    for _ in range(10):
        for i in ids[torch.randperm(len(ids))].split(512): o.zero_grad(); (n(a[i])-a[i]).square().mean().backward(); o.step()
    return n
def ae_err(n,x):
    with torch.no_grad(): return torch.cat([(n(b)-b).square().mean(1) for b in torch.from_numpy(x).split(4096)]).numpy()
def score(w,g,prof,F,y=None,log=print):
    """w: day,user + counts (sorted by day,user). F=None fits everything (needs y) and returns the frozen parts."""
    T=time.time(); d=(w.day-w.day.min()).to_numpy(copy=True); u=pd.factorize(w.user,sort=True)[0]; x=w[N].to_numpy(float); fit=F is None
    train=(d<150)&(y==0) if fit else d<150; cal=(d>=150)&(d<175); P=prof; mo=pd.to_datetime(w.day,unit='D').dt.to_period('M').astype(str).to_numpy(); role=np.full(len(w),'UNKNOWN',object); dept=role.copy()
    for m in np.unique(mo):
        old=[k for k in P.month.unique() if k<m]
        if old: q=P[P.month==max(old)].set_index('user_id'); k=mo==m; role[k]=w.user[k].map(q.role).fillna('UNKNOWN'); dept[k]=w.user[k].map(q.department).fillna('UNKNOWN')
    E,W=wrg(w,g,None if fit else F.wrg,90); log('graph',int(time.time()-T)); lx=np.log1p(x)
    if fit: F=types.SimpleNamespace(wrg=W,em=E[train].mean(0),es=np.maximum(E[train].std(0),1e-6),cm=lx[train].mean(0),cs=np.maximum(lx[train].std(0),1e-6))
    base=np.column_stack([behavioral_features((lx-F.cm)/F.cs,u,train)[0],np.clip((E-F.em)/F.es,-5,5),graph_context(w,g,train)]).astype('float32')
    full=np.column_stack([base,temporal_features(x,u,w.day.to_numpy()),peer_residuals(x,w.day.to_numpy(),role,dept)]).astype(float); log('features',int(time.time()-T))
    if fit: F.sb=StandardScaler().fit(base[train]); F.sf=StandardScaler().fit(full[train]); F.sc=StandardScaler().fit(full[cal]); F.lr=LogisticRegression(C=1,tol=1e-8,max_iter=3000).fit(F.sc.transform(full[cal]),y[cal])
    z,tr=replay(np.clip(F.sb.transform(base),-10,10).astype(float),u,pd.factorize(dept,sort=True)[0],d,train,'context_anchor'); b=F.lr.decision_function(F.sc.transform(full)); f=features(z,z[:,4])
    if fit: F.res=fit_linear(f[cal],y[cal],b[cal],.0001,True)[1]; F.rs=StandardScaler().fit(f[cal])
    c=json.load(open(H+'locked_configs.json'))['r42']['linear_weighted_adaptive']; sabm=b+c['lam']*np.clip(F.rs.transform(f)@np.array(F.res),-c['bound'],c['bound'])
    xx=np.clip(F.sf.transform(full),-10,10).astype('float32')
    if fit: F.ae=ae_fit(xx,train)
    e=ae_err(F.ae,xx)
    if fit: F.sa=StandardScaler().fit(e[cal,None])
    ae=F.sa.transform(e[:,None])[:,0]; k=d>=150; log('scores',int(time.time()-T)); assert np.isfinite(sabm).all() and np.isfinite(ae).all()
    return dict(day=d[k],user=w.user.to_numpy(str)[k],y=(y if y is not None else np.zeros(len(d),int))[k],C=np.column_stack([full,z,tr])[k].astype('float32'),sabm=sabm[k],ae=ae[k],counts=x.astype('int32'),count_day=d,count_user=w.user.to_numpy(str)),F
def windows(g): return g.groupby(['day','user'])[N].sum().reset_index().sort_values(['day','user']).reset_index(drop=True)
def cert(t,seed=1):
    f=U+f'PhD-Thesis/ATBIF/data/fusionitd_full/{REL[t][0]}/'; g=vary(pd.read_parquet(f+'work_rest_graph.parquet'),LEVEL,seed); w=windows(g); l=pd.read_parquet(f+'windows.parquet')[['day','user','label']]; y=w.merge(l,on=['day','user'],how='left',validate='one_to_one').label.to_numpy(copy=True)
    return w,g,pd.read_csv(U+f'PhD-Thesis/RO3_VARIATION_2026-12-24/inputs/profiles_{t}.csv',dtype=str).fillna('UNKNOWN'),y
if __name__=='__main__':
    torch.set_num_threads(2); log=lambda *a:print(*a,flush=True); w,g,p,y=cert('r42'); s,F=score(w,g,p,None,y,log); np.savez_compressed('/tmp/v_r42_2_91.npz',**s); pickle.dump(F,open('/tmp/frozen_r42.pkl','wb'))
    w,g,p,y=cert('r52'); s,_=score(w,g,p,F,y,log); np.savez_compressed('/tmp/v_r52_2_91.npz',**s); log('done')
