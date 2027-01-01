import sys; sys.path.insert(0,'/mnt/project-files/thesis/article_C/revision'); from common import *; from evalc import *
K='/mnt/project-files/thesis/article_C/revision/set3_data/'; A=pd.read_csv(K+'SEALED_changed_accounts.csv',dtype={'user':str}); H=pd.read_csv(K+'../set3_results/shares.csv'); H.columns=['c','u']+list(H.columns[2:]); o=[]
for c in range(1,9):
    U=np.unique(np.load(f'{K}scores{c}.npz')['user'].astype(str)); m=A[A.cohort==c-1].set_index('user').type; h=H[H.c==c].copy(); h['kind']=[m.get(U[i]) for i in h.u]; o.append(h)
R=pd.concat(o).rename(columns={'Graph|P+A+V':'real','RewiredNet|P+A+V':'net','Rewired|P+A+V':'all'}); print(len(R),R.kind.value_counts().to_dict()); print(R.groupby('kind')[['real','net','all']].mean().round(1)); print(R[['real','net','all']].mean()); r=np.random.default_rng(1)
for k,g in R.groupby('kind'):
    G=[x[['real','net','all']].to_numpy() for _,x in g.groupby('c')]; B=[]
    for b in range(4000):
        z=np.concatenate([G[i][r.integers(0,len(G[i]),len(G[i]))] for i in r.integers(0,8,8)]).mean(0); B.append((z[0]-z[1],z[0]-z[2]))
    print(k,np.percentile(B,[.5,99.5],axis=0).round(1).T.tolist())
R.to_csv('/root/w/CG/type3.csv',index=False)
