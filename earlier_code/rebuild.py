"""Rebuild the ATBIF score pipeline (WR-GNN, history, peers, SABM, autoencoder) from event counts, retrained on the changed data.
Same formulas, windows and settings as the archived code. r5.2 omits the 43 content cues, which cannot be recalculated from counts."""
import sys,json,os,time,numpy as np,pandas as pd,torch
U='/mnt/user-data/uploads/'; H=U+'Downloads/ATBIF_R41_TRANSFER/ATBIF_R41_FROZEN_TRANSFER/historical_source/'
sys.path[:0]=[H,U+'PhD-Thesis/ATBIF']
from vary import *
import types; 
from src.fusionitd_wrg import WRGReconstruction,make_graph,focal_mse
from src.learned_behavior_residual import behavioral_features
sys.modules['src.report_common_detection_metrics']=types.SimpleNamespace(sha256=None)
from src.robust_peer_features import temporal_features,peer_residuals
from run_v3 import replay
from run_v4 import features,fit_linear
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
REL={'r42':('r4.2',90),'r52':('r5.2',80)}
def embeddings(w,g,epochs,log):
    torch.manual_seed(42); np.random.seed(42); users=sorted(w.user.unique()); hosts=sorted(g.pc.unique()); nu=len(users); nn=nu+len(hosts)
    o=w.day.min(); gu=g.user.map(dict(zip(users,range(nu)))).to_numpy(); gv=g.pc.map(dict(zip(hosts,range(nu,nn)))).to_numpy(); gd=(g.day-o).to_numpy(); c=g[N].to_numpy(float); wk=g.work.to_numpy()
    st=[np.log1p(c[(gd<150)&(wk==p)]) for p in (0,1)]; mu=[x.mean(0) for x in st]; sd=[np.maximum(x.std(0),1e-6) for x in st]; last=int((w.day-o).max()); G={}
    for (d,p),ix in g.groupby([gd,wk]).indices.items(): G[d,p]=make_graph(gu[ix],gv[ix],c[ix],mu[p],sd[p],nn,nu)
    m=WRGReconstruction(32,.3); opt=torch.optim.Adam(m.parameters(),lr=.001)
    for ep in range(epochs):
        m.train(); state=m.initial_state(nn,'cpu')
        for s in range(0,150,7):
            opt.zero_grad(); L=[]
            for d in range(s,min(s+7,150)):
                for p in (0,1):
                    q=G.get((d,p))
                    if q is None: continue
                    y,state[p]=m.periods[p](q,state[p]); L.append(focal_mse(y,q.attributes))
            if L: l=torch.stack(L).mean(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
            state=[x.detach() for x in state]
        if ep%20==0: log('epoch',ep,float(l.detach()))
    m.eval(); E=np.zeros((len(w),64),np.float32); state=m.initial_state(nn,'cpu'); wu=w.user.map(dict(zip(users,range(nu)))).to_numpy(); byday=w.groupby(w.day-o).indices
    with torch.no_grad():
        for d in range(last+1):
            for p in (0,1):
                q=G.get((d,p))
                if q is not None: _,state[p]=m.periods[p](q,state[p])
            if d in byday: E[byday[d]]=torch.cat([h[wu[byday[d]]] for h in state],1).numpy()
    return E
def graph_context(w,g,train):
    key=pd.MultiIndex.from_frame(w[['day','user']]); tk=key[train]; ek=pd.MultiIndex.from_frame(g[['day','user']])
    known=g.loc[ek.isin(tk),['user','pc']].drop_duplicates(); novel=~pd.MultiIndex.from_frame(g[['user','pc']]).isin(pd.MultiIndex.from_frame(known))
    C=lambda p:p.groupby(['day','user'])[N].sum().reindex(key,fill_value=0).to_numpy(float); Q=lambda p:p.groupby(['day','user']).pc.nunique().reindex(key,fill_value=0).to_numpy(float)
    a,b=g[g.work==1],g[g.work==0]; t=C(g); r=C(b); 
    return np.column_stack([np.log1p(C(a)),np.log1p(r),r/(t+1),np.log1p(np.column_stack([Q(a),Q(b),Q(g)])),np.log1p(Q(g[novel])),C(g[novel])/(t+1)]).astype(np.float32)
class Net(torch.nn.Module):
    def __init__(s,n):
        super().__init__(); L,A=torch.nn.Linear,torch.nn.GELU; s.enc=torch.nn.Sequential(L(n,128),A(),L(128,32)); s.dec=torch.nn.Sequential(L(32,128),A(),L(128,n))
    def forward(s,x): return s.dec(s.enc(x))
def autoencoder(x,train,cal):
    torch.manual_seed(42); a=torch.from_numpy(x); ids=torch.from_numpy(np.flatnonzero(train)); n=Net(x.shape[1]); o=torch.optim.AdamW(n.parameters(),lr=.001)
    for _ in range(10):
        for i in ids[torch.randperm(len(ids))].split(512): o.zero_grad(); (n(a[i])-a[i]).square().mean().backward(); o.step()
    with torch.no_grad(): e=torch.cat([(n(b)-b).square().mean(1) for b in a.split(4096)]).numpy()
    return StandardScaler().fit(e[cal,None]).transform(e[:,None])[:,0]
def rebuild(t,level,seed,log=print):
    T=time.time(); r,ep=REL[t]; F=U+f'PhD-Thesis/ATBIF/data/fusionitd_full/{r}/'
    w0=pd.read_parquet(F+'windows.parquet').sort_values('row_id').reset_index(drop=True); g=vary(pd.read_parquet(F+'work_rest_graph.parquet'),level,seed)
    w=w0[['row_id','day','user']].merge(g.groupby(['day','user'])[N].sum().reset_index(),on=['day','user'],how='left',validate='one_to_one'); assert w[N].notna().all().all() and (w.row_id==w0.row_id).all()
    y=w0.label.to_numpy(copy=True); d=(w.day-w.day.min()).to_numpy(copy=True); train=(d<150)&(y==0); cal=(d>=150)&(d<175); u=pd.factorize(w.user,sort=True)[0]; x=w[N].to_numpy(float)
    P=pd.read_csv(U+f'PhD-Thesis/RO3_VARIATION_2026-12-24/inputs/profiles_{t}.csv',dtype=str).fillna('UNKNOWN'); mo=pd.to_datetime(w.day,unit='D').dt.to_period('M').astype(str).to_numpy(); role=np.full(len(w),'UNKNOWN',object); dept=role.copy()
    for m in np.unique(mo):
        old=[k for k in P.month.unique() if k<m]
        if old: q=P[P.month==max(old)].set_index('user_id'); k=mo==m; role[k]=w.user[k].map(q.role).fillna('UNKNOWN'); dept[k]=w.user[k].map(q.department).fillna('UNKNOWN')
    log(t,level,seed,'inputs',int(time.time()-T)); ef=f'/tmp/e_{t}_{level}_{seed}.npy'; E=np.load(ef) if os.path.exists(ef) else embeddings(w,g,ep,log); np.save(ef,E); E=(E-E[train].mean(0))/np.maximum(E[train].std(0),1e-6); log('embeddings',int(time.time()-T))
    lx=np.log1p(x); ctx=(lx-lx[train].mean(0))/np.maximum(lx[train].std(0),1e-6)
    base=np.column_stack([behavioral_features(ctx,u,train)[0],np.clip(E,-5,5),graph_context(w,g,train)]).astype('float32'); hist=temporal_features(x,u,w.day.to_numpy()); peer=peer_residuals(x,w.day.to_numpy(),role,dept)
    full=np.column_stack([base,hist,peer]).astype(float); log('features',int(time.time()-T))
    bx=np.clip(StandardScaler().fit(base[train]).transform(base),-10,10).astype(float); z,tr=replay(bx,u,pd.factorize(dept,sort=True)[0],d,train,'context_anchor')
    sc=StandardScaler().fit(full[cal]); lr=LogisticRegression(C=1,tol=1e-8,max_iter=3000).fit(sc.transform(full[cal]),y[cal]); b=lr.decision_function(sc.transform(full))
    f=features(z,z[:,4]); fn,_=fit_linear(f[cal],y[cal],b[cal],.0001,True); c=json.load(open(H+'locked_configs.json'))[t]['linear_weighted_adaptive']; sabm=b+c['lam']*np.clip(fn(f),-c['bound'],c['bound'])
    ae=autoencoder(np.clip(StandardScaler().fit(full[train]).transform(full),-10,10).astype('float32'),train,cal); log('scores',int(time.time()-T))
    k=d>=150
    np.savez_compressed(f'/tmp/v_{t}_{level}_{seed}.npz',row_id=w.row_id.to_numpy()[k],day=d[k],user=w.user.to_numpy(str)[k],y=y[k],C=np.column_stack([full,z,tr])[k].astype('float32'),sabm=sabm[k],ae=ae[k],counts=x.astype('int32'),count_day=d,count_user=w.user.to_numpy(str))
    log('done',int(time.time()-T))
if __name__=='__main__': torch.set_num_threads(int(sys.argv[4]) if len(sys.argv)>4 else 1); rebuild(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),lambda *a:print(*a,flush=True))
