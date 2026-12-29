"""python desc.py COHORT : 24 link descriptors on the planted data, real and shuffled"""
import sys; sys.path.insert(0,'/mnt/project-files/thesis/article_C/revision'); from common import *; from evalc import top,rk,ap
torch.set_num_threads(1); c=int(sys.argv[1]); I='/root/pc/in/'; w,g,_,y=simulated(I+f'cohort{c}_edges.csv.gz',I+f'cohort{c}_confirmed_incidents.csv'); tr=pd.read_csv(I+f'truth{c}.csv',dtype={'user':str}); d=(w.day-w.day.min()).to_numpy(); us=w.user.to_numpy(str); train=d<150; od=np.lexsort((d,us)); ds,uu,yc=d[od],us[od],y[od]; ca=(ds>=150)&(ds<175); ev=ds>=200; g0=int(w.day.min()-ORIGIN)
sz=pd.Series(tr['size'].to_numpy(),index=pd.MultiIndex.from_arrays([tr.day-g0,tr.user])).reindex(pd.MultiIndex.from_arrays([ds[ev],uu[ev]])).fillna(0).to_numpy(); assert (sz>0).sum()==len(tr); o=[]
for v,h in(('real',g),('shuf',rewire(g))):
    X=graph_context(w,h,train)[od]; s=M.probe(X[ca].astype(float),yc[ca],X[ev].astype(float)); f=top(ds[ev],uu[ev],s); k=sz>0; o.append(pd.DataFrame(dict(user=uu[ev][k],size=sz[k],hit=100.*f[k])).groupby(['user','size']).hit.mean().reset_index().assign(cohort=c,net='desc',v=v,AP=ap(k,rk(ds[ev],s))))
pd.concat(o).to_csv(f'/root/pc/desc{c}.csv',index=False)
