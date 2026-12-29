"""New training of the graph network against the locked scores of set 2."""
from evalc import *; from multiprocessing import Pool
K='/mnt/project-files/thesis/ro2_published/run1/'; T,A=[pd.read_csv(K+f,dtype={'user':str}) for f in('SEALED_malicious_days.csv','SEALED_changed_accounts.csv')]
def f(c):
    z=np.load(f'/root/rc/s2/r{c}.npz'); o=np.load(f'/tmp/v_ro2/c{c}.npz'); d,u,y,kind,rc=truth(z,c-1,T,A); m=kind!=MAINX; S=lambda n:sup(rk(d,z[n])); V=S('V'); r=[]
    for a,b in(('Graph','Graph'),('Graph+H','History'),('Full','Full')):
        P,Q=S(a+'|P'),S(a+'|A')
        for k,q in(('P',P),('P+R',P+Q),('P+R+C',P+Q+V)): w=o[b+'|'+k]; i,j=top(d,u,q),top(d,u,w); r.append((c,a,k,ap(y[m],rk(d,q)[m]),ap(y[m],rk(d,w)[m]),100*(i&j).sum()/i.sum()))
    return r
if __name__=='__main__':
    with Pool(2) as p: R=pd.DataFrame(sum(p.map(f,range(1,9)),[]),columns='cohort rep sig new locked same'.split())
    R.to_csv('results/rerun.csv',index=False); print(R.groupby(['rep','sig'])[['new','locked','same']].agg(['mean','min','max']).round(3).to_string())
