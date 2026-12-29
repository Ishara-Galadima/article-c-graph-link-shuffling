"""Compute every signal for one dataset. python cells.py SOURCE EMBED_PREFIX OUT.npz [locked]
'locked' computes only what the set 3 protocol names. The list of changed accounts is never read here."""
from common import *
from sklearn.ensemble import IsolationForest,HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPClassifier
torch.set_num_threads(1); T=time.time(); src,pre,out=sys.argv[1:4]; locked='locked' in sys.argv; iscert=src.startswith('cert')
w,g,P,y=source(src); mo=pd.to_datetime(w.day,unit='D').dt.to_period('M').astype(str).to_numpy(); role=np.full(len(w),'UNKNOWN',object); dept=role.copy()
for m in np.unique(mo):
    old=[k for k in P.month.unique() if k<m]
    if old: q=P[P.month==max(old)].set_index('user_id'); k=mo==m; role[k]=w.user[k].map(q.role).fillna('UNKNOWN'); dept[k]=w.user[k].map(q.department).fillna('UNKNOWN')
d=(w.day-w.day.min()).to_numpy(copy=True); us=w.user.to_numpy(str); u=pd.factorize(w.user,sort=True)[0]; x=w[N].to_numpy(float); l=np.log1p(x)
train=(d<150)&(y==0) if iscert else d<150; z=lambda a:(a-a[train].mean(0))/np.maximum(a[train].std(0),1e-6); f32=lambda a:np.asarray(a,'float32'); em=lambda v:f32(np.clip(z(np.load(f'{pre}_{v}.npy').astype(float)),-5,5))
S10=f32(behavioral_features(z(l),u,train)[0]); D=graph_context(w,g,train); Dr=graph_context(w,rewire(g),train); H=temporal_features(x,u,w.day.to_numpy()); C=peer_residuals(x,w.day.to_numpy(),role,dept); H,C,D,Dr=map(f32,(H,C,D,Dr)); E=em('real'); Er=em('rewired'); c=np.column_stack; del g,mo,dept
# built one at a time to limit memory
R={'Counts':lambda:l0,'Graph':lambda:c([S10,E,D]),'Graph rewired':lambda:c([S10,Er,Dr]),'Graph+H':lambda:c([S10,E,D,H]),'Full':lambda:c([S10,E,D,H,C])}; l0=f32(l)
if 1:
    R|={'Counts+H':lambda:c([l0,H]),'Counts+C':lambda:c([l0,C]),'Graph+C':lambda:c([S10,E,D,C]),'G learned':lambda:E,'G descriptors':lambda:D,'G scaled':lambda:S10,'G links':lambda:D[:,15:24],'G work-rest':lambda:D[:,:15],'G rewired learned only':lambda:Er,'G no learned':lambda:c([S10,D]),'G rewired learned':lambda:c([S10,Er,D])}
    if os.path.exists(pre+'_nostate.npy'): En=em('nostate'); R|={'G no state':lambda:c([S10,En,D]),'G no state+H':lambda:c([S10,En,D,H])}
    if os.path.exists(pre+'_seed7.npy'): R['G seed7']=lambda:c([S10,em('seed7'),D])
R={k:v for k,v in R.items() if k in('G no state','G no state+H','G seed7')}
o=np.lexsort((d,us)); d,us,l,role,train,y=d[o],us[o],l[o],role[o].astype(str),train[o],y[o]; ui=np.unique(us,return_inverse=True)[1]; cal=(d>=150)&(d<175); ev=d>=200; 
res={'day':d[ev].astype('int16'),'user':us[ev]}
def fitcal(m,X): s=StandardScaler().fit(X[cal]); m.fit(s.transform(X[cal]),y[cal]); return m.predict_proba(s.transform(X[ev]))[:,1]
for n,X in R.items():
    X=f32(X())[o]; res[n+'|P']=f32(M.probe(X[cal].astype(float),y[cal],X[ev].astype(float))); res[n+'|A']=f32(M.reconstruction(X,train,ev))
    if not locked and n in('Counts','Graph','Full'):
        res[n+'|Pcal']=np.r_[0.]; k=np.flatnonzero(cal); inc=pd.unique(us[k][y[k]==1]); 
        for q in (1,2):
            yy=y[k]*np.isin(us[k],inc[:q])
            if q<len(inc): res[f'{n}|P{q}']=f32(M.probe(X[k].astype(float),yy,X[ev].astype(float)))
        r=np.random.default_rng(1); res[n+'|Pshuffled']=f32(M.probe(X[k].astype(float),r.permutation(y[k]),X[ev].astype(float)))
        res[n+'|GBT']=f32(fitcal(HistGradientBoostingClassifier(random_state=42,max_iter=100,min_samples_leaf=5),X)); res[n+'|RF']=f32(fitcal(RandomForestClassifier(n_estimators=200,min_samples_leaf=3,class_weight='balanced_subsample',random_state=42),X)); res[n+'|MLP']=f32(fitcal(MLPClassifier((32,),alpha=.01,early_stopping=False,max_iter=60,random_state=42),X))
    print(n,round(time.time()-T),flush=True)
def dev(l,d,ui,role,least=5,own=True,peers=True):
    """method.peer_adjusted with the choices exposed: smallest role group, own value in the median, and colleagues on or off."""
    g=pd.DataFrame(l).groupby(ui); n=g.cumcount().to_numpy(); m=np.maximum(n,1)[:,None]; mu=(g.cumsum().to_numpy()-l)/m; v=(pd.DataFrame(l*l).groupby(ui).cumsum().to_numpy()-l*l)/m-mu**2
    Z=(l-mu)/np.maximum(np.sqrt(np.maximum(v,0)),.25); Z[n<20]=0
    if not peers: return (np.maximum(0,Z)**2).sum(1)
    F=pd.DataFrame(Z); q=F.groupby([d,role]); s=q[0].transform('size').to_numpy(); al=F.groupby(d).transform('median').to_numpy()
    if own: med=q.transform('median').to_numpy()
    else:   # median of the others in the group
        med=np.zeros_like(Z)
        for ix in q.indices.values():
            k=len(ix)
            if k<2: continue
            a=Z[ix]; r=np.argsort(np.argsort(a,0,kind='stable'),0,kind='stable'); t=np.sort(a,0); lo,hi=(k-2)//2,(k-1)//2; pick=lambda j:np.take_along_axis(t,j+(r<=j),0); med[ix]=(pick(np.full_like(r,lo))+pick(np.full_like(r,hi)))/2
    return (np.maximum(0,Z-np.where((s>=least)[:,None],med,al))**2).sum(1)
v0=M.peer_adjusted(l,d,ui,role); assert np.allclose(v0,dev(l,d,ui,role)); res['V']=f32(v0[ev])
if 0:
    for k in(3,10): res[f'V min{k}']=f32(dev(l,d,ui,role,k)[ev])
    res['V others']=f32(dev(l,d,ui,role,5,False)[ev]); res['Personal z']=f32(dev(l,d,ui,role,peers=False)[ev])
    F=pd.DataFrame(l); q=F.groupby([d,role]); a=np.where((q[0].transform('size').to_numpy()>=5)[:,None],q.transform('median'),F.groupby(d).transform('median')); res['Colleague z']=f32((np.maximum(0,l-a)**2).sum(1)[ev])
    s=StandardScaler().fit(l[train]); a=s.transform(l); r=np.random.default_rng(42); k=r.choice(np.flatnonzero(train),20000,replace=False)
    res['Isolation forest']=f32(-IsolationForest(n_estimators=200,random_state=42).fit(a[k]).score_samples(a[ev])); res['LOF']=f32(-LocalOutlierFactor(n_neighbors=20,novelty=True).fit(a[k]+r.normal(0,1e-3,(len(k),5))).score_samples(a[ev]))
res={k:v for k,v in res.items() if not k.endswith('Pcal')}
if iscert: res['y']=y[ev].astype('int8')
assert all(np.isfinite(v).all() for k,v in res.items() if k!='user'); np.savez(out,**res); print('done',src,len(res),round(time.time()-T),flush=True)
