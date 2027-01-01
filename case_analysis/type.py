"""Per misuse type, set 2: complete, network links shuffled, descriptors shuffled as well, daily counts only. Descriptive with two-level bootstrap. Exploratory."""
import sys; sys.path.insert(0,'/mnt/project-files/thesis/article_C/revision'); from common import *; from evalc import *; from extra import T,A
from multiprocessing import Pool
V={'real':'Graph','net':'G rewired learned','all':'Graph rewired'}
def one(c):
    f=np.load(f'/root/rc/s2/r{c}.npz'); d,u,y,kind,rc=truth({'day':f['day'],'user':f['user']},c-1,T,A); q=y&(kind!=MAINX); W=sup(rk(d,f['V'])); o={}
    for n,k in V.items(): s=sup(rk(d,f[k+'|P']))+sup(rk(d,f[k+'|A']))+W; o[n]=top(d,u,s)[q]
    o['cnt']=top(d,u,sup(rk(d,f['Counts|P'])))[q]
    return pd.DataFrame(o).assign(u=u[q],kind=kind[q],c=c).groupby(['c','u','kind']).mean().reset_index()
with Pool(3) as p: R=pd.concat(p.map(one,range(1,9)))
R.to_csv('/root/w/CG/type.csv',index=False); print(R.groupby('kind')[['real','net','all','cnt']].mean().mul(100).round(1)); print(R[['real','net','all','cnt']].mean()*100)
r=np.random.default_rng(1)
for k,g in R.groupby('kind'):
    G=[x[['real','net','all']].to_numpy()*100 for _,x in g.groupby('c')]; B=[]
    for b in range(4000):
        z=np.concatenate([G[i][r.integers(0,len(G[i]),len(G[i]))] for i in r.integers(0,8,8)]).mean(0); B.append((z[0]-z[1],z[0]-z[2]))
    print(k,np.percentile(B,[.5,99.5],axis=0).round(1).T.tolist())
