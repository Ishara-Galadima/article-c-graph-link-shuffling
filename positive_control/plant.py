"""python plant.py COHORT -> /root/pc/in/cohortC_edges.csv.gz, confirmed, truth"""
import sys,os; import numpy as np,pandas as pd
c=int(sys.argv[1]); S='/mnt/project-files/thesis/ro2_published/run1/'; O='/root/pc/in/'; os.makedirs(O,exist_ok=True); r=np.random.default_rng([20261229,c]); g=pd.read_csv(S+f'cohort{c}_edges.csv.gz',dtype={'user':str,'pc':str})
A=pd.read_csv(S+'SEALED_changed_accounts.csv',dtype={'user':str}); bad=set(A.user[A.cohort==c-1]); act={u:set(x) for u,x in g[g.work==1].groupby('user').day.unique().items() if u not in bad}; main=g[g.day<150].groupby(['user','pc']).size().reset_index(name='k').sort_values('k').groupby('user').pc.last()
pool=[u for u in r.permutation(sorted(act)) if u in main.index and len([x for x in act[u] if x<150])>=60 and len([x for x in act[u] if x>=200])>=80]; T=[]; C=[]; n0=g[['n_logon','n_device','n_file','n_http','n_email']].sum().sum(); hub={}
for z,lo,hi,nd in [(4,150,174,5)]+[(2,200,None,10)]*4+[(4,200,None,10)]*2+[(8,200,None,10)]:
    while True:
        G=[pool.pop() for _ in range(z)]; com=np.array(sorted(set.intersection(*[act[u] for u in G]))); com=com[(com>=lo)&(com<=(hi or 10**6))]
        if len(com)>=nd: break
    k=r.integers(0,len(com)-nd+1); D=com[k:k+nd]; h=main[G[0]]
    for u in G:
        for x in D: hub[(u,x)]=h; (C if hi else T).append((u,int(x),z))
q=pd.MultiIndex.from_frame(g[['user','day']]); H=pd.Series(hub); k=q.isin(H.index)&(g.work==1).to_numpy(); g.loc[k,'pc']=H.reindex(q[k]).to_numpy(); g=g.groupby(['day','user','pc','work']).sum().reset_index(); assert g[['n_logon','n_device','n_file','n_http','n_email']].sum().sum()==n0
g.to_csv(O+f'cohort{c}_edges.csv.gz',index=False,compression={'method':'gzip','compresslevel':4}); pd.DataFrame(C,columns=['user','day','size'])[['user','day']].to_csv(O+f'cohort{c}_confirmed_incidents.csv',index=False); pd.DataFrame(T,columns=['user','day','size']).to_csv(O+f'truth{c}.csv',index=False); print(c,k.sum(),len(T),len(C))
