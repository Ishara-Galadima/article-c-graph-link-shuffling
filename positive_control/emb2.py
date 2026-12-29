"""Train a local baseline on one cohort of set 2 without labels, then compute its P and A signals. python emb.py msgl|athitd COHORT EPOCHS OUT_PREFIX [seed]; EPOCHS such as 5,20 saves the signals after each of these epochs of one training"""
import sys; sys.path[:0]=['/mnt/project-files/thesis/article_C/revision','/mnt/project-files/thesis/survey_empirical']
from common import *; import importlib.util as iu
sp=iu.spec_from_file_location('sm','/mnt/project-files/thesis/survey_empirical/methods.py'); sm=iu.module_from_spec(sp); sp.loader.exec_module(sm); F=torch.nn.functional
name,c,ep,out=sys.argv[1],int(sys.argv[2]),sorted(map(int,sys.argv[3].split(','))),sys.argv[4]; seed=int(sys.argv[5]) if len(sys.argv)>5 else 42; torch.set_num_threads(1); T=time.time()
if c>4: ep=ep[:1]   # sensitivity to longer training on cohorts 1-4 only
DIR,SH=sys.argv[6],sys.argv[7]; w,g,P,y=simulated(f'{DIR}cohort{c}_edges.csv.gz',f'{DIR}cohort{c}_confirmed_incidents.csv'); g=rewire(g) if SH=='shuf' else g; d=(w.day-w.day.min()).to_numpy(); names,u=np.unique(w.user.astype(str).to_numpy(),return_inverse=True); early=d<150
g['row']=pd.MultiIndex.from_frame(w[['day','user']]).get_indexer(pd.MultiIndex.from_frame(g[['day','user']])); assert (g.row>=0).all() and g.row.nunique()==len(w)
q={p:np.zeros((len(w),5)) for p in(0,1)}
for p in(0,1): k=(g.work==p).to_numpy(); np.add.at(q[p],g.row.to_numpy()[k],g.loc[k,N].to_numpy(float))
X=np.log1p(np.column_stack([q[1],q[0],g.groupby('row').pc.nunique().reindex(range(len(w))).to_numpy(float)])); X=((X-X[early].mean(0))/np.maximum(X[early].std(0),1e-6)).astype('float32')
mo=pd.to_datetime(w.day,unit='D').dt.to_period('M').astype(str).to_numpy(); role=np.full(len(w),'UNKNOWN',object)
for m in np.unique(mo):
    old=[k for k in P.month.unique() if k<m]
    if old: k=mo==m; role[k]=w.user[k].map(P[P.month==max(old)].set_index('user_id').role).fillna('UNKNOWN')
rc=pd.factorize(role,sort=True)[0]; rc[role=='UNKNOWN']=-1
class D(sm.Data):
    def __init__(s):
        s.X,s.day,s.user,s.role=X,d,u,rc; n=len(d); tab=np.full((u.max()+1,d.max()+sm.SEQ),n); tab[u,d+sm.SEQ-1]=np.arange(n); s.loc=tab[u[:,None],d[:,None]+np.arange(sm.SEQ)]; s.S=np.vstack([np.column_stack([X,np.ones(n)]),np.zeros((1,12))]).astype('float32'); s.early=np.flatnonzero(early)
        if name=='athitd':
            own=g[N].to_numpy(float); oth=g.groupby(['day','pc'])[N].transform('sum').to_numpy(float)-own; f=g.work.to_numpy(float); sl=g.groupby('row').cumcount().to_numpy(); o=sl<9; s.E=np.zeros((n+1,9,12),'float32'); s.E[g.row.to_numpy()[o],sl[o]]=np.column_stack([np.log1p(oth),np.log1p(own),f,1-f])[o]; print('dropped edges',int((~o).sum()),flush=True)
us=w.user.to_numpy(str); od=np.lexsort((d,us)); ds,uss,ys=d[od],us[od],y[od]; cal=(ds>=150)&(ds<175); ev=ds>=200; train=ds<150; assert ys[cal].sum()==ys.sum()>0
def save(Z,k):
    rs=torch.get_rng_state(); Z=Z[od]; f=f'{out}_{k}.npz'; np.savez(f,day=ds[ev].astype('int16'),user=uss[ev],P=M.probe(Z[cal].astype(float),ys[cal],Z[ev].astype(float)).astype('float32'),A=M.reconstruction(Z.astype('float32'),train,ev).astype('float32')); torch.set_rng_state(rs); print('saved',f,Z.shape,round(time.time()-T),flush=True)
D=D(); del g; torch.manual_seed(seed); rng=np.random.default_rng(seed)
if name=='msgl':
    net=sm.MSGL(11); o=torch.optim.Adam(net.parameters(),lr=.0025); by=[np.flatnonzero(d==k) for k in np.unique(d)]; tr=[i for i in by if d[i[0]]<150]; r=lambda i:torch.from_numpy(rc[i])
    for e in range(ep[-1]):
        for i in tr: x=D.seq(i); t=x[:,-1,:-1].clone(); x[:,-1,:-1]=t.masked_fill(torch.rand_like(t)<.3,0.); _,p,pen=net(x,r(i)); L=F.mse_loss(p,t)+.001*pen; sm.step(o,net,L)
        print(e,round(float(L),4),round(time.time()-T),flush=True)
        if e+1 in ep:
            with torch.no_grad(): Z=np.concatenate([net(D.seq(i),r(i))[0].numpy() for i in by])
            save(Z,e+1)
else:
    net=sm.LocalTemporal(11); o=torch.optim.Adam(net.parameters(),lr=.0025)
    for e in range(ep[-1]):
        for i in sm.batches(D.early,512,rng): x,E=D.seq(i),D.edge(i); t=x[:,-1,:-1].clone(); n=torch.rand_like(t)<.3; x[:,-1,:-1]=t.masked_fill(n,0.); E[:,-1,:,5:10]=E[:,-1,:,5:10].masked_fill((n[:,:5]|n[:,5:10])[:,None],0.); _,p=net(x,E); L=F.mse_loss(p,t); sm.step(o,net,L)
        print(e,round(float(L),4),round(time.time()-T),flush=True)
        if e+1 in ep:
            with torch.no_grad(): Z=np.concatenate([net(D.seq(i),D.edge(i))[0].numpy() for i in np.array_split(np.arange(len(d)),len(d)//4096+1)])
            save(Z,e+1)
