"""python run.py SET SEED COHORT OUT.npz : train on real and on shuffled links, then score. The list of insiders is not read."""
import sys; sys.path[:0]=['/mnt/project-files/thesis/article_C/revision','/mnt/project-files/thesis/article_C/repeat_training']
from common import *; import fast,os
torch.set_num_threads(1); T=time.time(); st,s,c,out=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]
DIR={'2':'/mnt/project-files/thesis/ro2_published/run1','3':'/root/rc/k3/out'}[st]; src=f'sim:{DIR}:{c}'; w,g,P,y=source(src)
if s==42: E,Er=[np.load(f'/root/rc/s{st}/c{c}_{v}.npy') for v in('real','rewired')]          # check of the scoring code only
else:
    ms=torch.manual_seed; torch.manual_seed=lambda _:ms(s)
    E,_=wrg(w,g,None,90); print('real',round(time.time()-T),flush=True); Er,_=wrg(w,rewire(g,2026+s),None,90); print('shuffled',round(time.time()-T),flush=True); torch.manual_seed=ms
d=(w.day-w.day.min()).to_numpy(copy=True); us=w.user.to_numpy(str); u=pd.factorize(w.user,sort=True)[0]; x=w[N].to_numpy(float); l=np.log1p(x)
train=d<150; z=lambda a:(a-a[train].mean(0))/np.maximum(a[train].std(0),1e-6); f32=lambda a:np.asarray(a,'float32'); em=lambda v:f32(np.clip(z(v.astype(float)),-5,5))
S10=f32(behavioral_features(z(l),u,train)[0]); D=f32(graph_context(w,g,train)); E,Er=em(E),em(Er); del g
o=np.lexsort((d,us)); d,us,train,y=d[o],us[o],train[o],y[o]; cal=(d>=150)&(d<175); ev=d>=200; res={'day':d[ev].astype('int16'),'user':us[ev]}
for n,e in(('real',E),('shuffled',Er)):
    X=f32(np.column_stack([S10,e,D]))[o]; res[n+'|P']=f32(M.probe(X[cal].astype(float),y[cal],X[ev].astype(float))); res[n+'|A']=f32(M.reconstruction(X,train,ev,seed=s))
assert all(np.isfinite(v).all() for k,v in res.items() if k!='user'); np.savez_compressed(out+'.tmp.npz',**{k:v for k,v in res.items() if k!='user'},users=np.array(sorted(set(res['user']))),ucode=np.unique(res['user'],return_inverse=True)[1].astype('int16')); os.replace(out+'.tmp.npz',out); print('done',round(time.time()-T),flush=True)
