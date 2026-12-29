"""RO1 and RO2 confirmation test, scoring one cohort. Reads the activity file and the few confirmed incidents of days 150-174 only.
Never reads the sealed list. Writes one row per employee-day from day 200 with every score that will be compared.
Usage: python score_test.py EDGES CONFIRMED OUT.npz"""
import sys; sys.path[:0]=['../ro3_variation','../ro3_stage1']
from pipeline import *; import method as M
ORIGIN=14611  # day 0 of the r6.2 counts = 2 January 2010
if __name__=='__main__':
    torch.set_num_threads(2); T=time.time(); log=lambda *a:print(*a,int(time.time()-T),flush=True)
    g=pd.read_csv(sys.argv[1],dtype={'user':str,'pc':str}); g['day']+=ORIGIN; w=windows(g); c=pd.read_csv(sys.argv[2],dtype={'user':str}); assert c.day.between(150,174).all()
    y=pd.MultiIndex.from_frame(w[['user','day']]).isin(pd.MultiIndex.from_arrays([c.user,c.day+ORIGIN])).astype(int); assert y.sum()==len(c)
    P=pd.read_csv(U+'PhD-Thesis/RO3_STAGE2_2026-12-24/inputs/profiles_r62.csv',dtype=str).fillna('UNKNOWN'); mo=pd.to_datetime(w.day,unit='D').dt.to_period('M').astype(str).to_numpy(); role=np.full(len(w),'UNKNOWN',object); dept=role.copy()
    for m in np.unique(mo):
        old=[k for k in P.month.unique() if k<m]
        if old: q=P[P.month==max(old)].set_index('user_id'); k=mo==m; role[k]=w.user[k].map(q.role).fillna('UNKNOWN'); dept[k]=w.user[k].map(q.department).fillna('UNKNOWN')
    d=(w.day-w.day.min()).to_numpy(copy=True); u=pd.factorize(w.user,sort=True)[0]; x=w[N].to_numpy(float); lx=np.log1p(x); train=d<150
    E,_=wrg(w,g,None,90); log('graph'); z=lambda a:(a-a[train].mean(0))/np.maximum(a[train].std(0),1e-6)
    base=np.column_stack([behavioral_features(z(lx),u,train)[0],np.clip(z(E),-5,5),graph_context(w,g,train)]).astype('float32')
    full=np.column_stack([base,temporal_features(x,u,w.day.to_numpy()),peer_residuals(x,w.day.to_numpy(),role,dept)]).astype("float32"); log("features")
    o=np.lexsort((d,w.user.to_numpy(str))); s=M.scores(d[o],w.user.to_numpy(str)[o],x[o],full[o].astype("float32"),role[o].astype(str),train[o],y[o]); log('scores')
    np.savez_compressed(sys.argv[3],**s); print('rows',len(s['day']),'columns',len(s))
