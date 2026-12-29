"""Intervals for the network without memory on set 2 (exploratory)."""
from summ_cells import *; from evalc import boot_mean
K='/mnt/project-files/thesis/ro2_published/run1/'; T,A=[pd.read_csv(K+f,dtype={'user':str}) for f in('SEALED_malicious_days.csv','SEALED_changed_accounts.csv')]; SH=[]
for c in range(1,9):
    z=dict(np.load(f'/root/rc/s2/r{c}.npz')); x=np.load(f'/root/rc/s2/x{c}.npz'); d,u,y,kind,rc=truth(z,c-1,T,A); k=y&(kind!=MAINX); S=lambda v:sup(rk(d,v)); V=S(z['V'])
    Q={n:S(q[n+'|P'])+S(q[n+'|A'])+V for n,q in(('Graph',z),('G no learned',z),('G no state',x),('G no state+H',x))}
    SH.append(pd.DataFrame({n:100*pd.Series(top(d,u,q)[k]).groupby(u[k]).mean() for n,q in Q.items()}).assign(cohort=c))
S=pd.concat(SH).set_index('cohort',append=True).swaplevel(); print(S.mean()); R=[]
for a,b in(('Graph','G no state'),('G no state','G no learned'),('G no state+H','G no state')): v=boot_mean(S[a]-S[b]); print(a,'-',b,np.round(v,2)); R.append([a,b,*v])
pd.DataFrame(R,columns=['a','b','share','lo','hi']).to_csv('results/nostate_ci.csv',index=False)
