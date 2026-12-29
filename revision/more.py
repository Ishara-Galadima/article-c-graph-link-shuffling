"""python more.py published | cert | first | nostate"""
import sys; from summ_cells import *
K='/mnt/project-files/thesis/ro2_published/run1/'; T,A=[pd.read_csv(K+f,dtype={'user':str}) for f in('SEALED_malicious_days.csv','SEALED_changed_accounts.csv')]
def pub(c):
    z=dict(np.load(K+f'p{c}.npz')); d,u,y,kind,rc=truth(z,c-1,T,A); m=kind!=MAINX; o=[]
    for n in('BRITD','ISFL'): w=work(d,u,y,kind,rc,z[n]); w.update(cohort=c,m=n,AP=ap(y[m],rk(d,z[n])[m])); w['first']=' '.join(map(str,w['first'])); o.append(w)
    return o
def cert(a):
    t,s=a; z=dict(np.load(f'/root/rc/cert/r_{t}_{s}.npz')); d=z['day'].astype(int); u=pd.factorize(z['user'])[0]; y=z['y']>0; kind=np.full(len(d),'x'); o=[]
    for n,q in cells(z,d): w=work(d,u,y,kind,np.zeros(len(d),bool),q); o.append(dict(rel=t,draw=s,m=n,AP=ap(y,rk(d,q)),share=w['share'],reached=w['reached'],n=w['n']))
    return o
def nos(c):
    z=dict(np.load(f'/root/rc/s2/x{c}.npz'))|{'V':np.load(f'/root/rc/s2/r{c}.npz')['V']}; d,u,y,kind,rc=truth(z,c-1,T,A); m=kind!=MAINX; o=[]
    for n,q in cells({k:v for k,v in z.items() if 'seed7' not in k},d): w=work(d,u,y,kind,rc,q); o.append(dict(cohort=c,m=n,AP=ap(y[m],rk(d,q)[m]),share=w['share'],reached=w['reached'],role=w['role']))
    return o
if __name__=='__main__':
    k=sys.argv[1]
    with Pool(2) as p:
        if k=='published': R=pd.DataFrame(sum(p.map(pub,range(1,9)),[])); G=R.groupby('m')[['AP','share','precision','false_day','per_insider']].mean().join(R.groupby('m')[['reached','role']].sum())
        if k=='cert': R=pd.DataFrame(sum(p.map(cert,[(t,s) for t in('r42','r52') for s in(1,2,3)]),[])); G=R.groupby(['m','rel'],sort=False)[['AP','share','reached']].mean().unstack()
        if k=='nostate': R=pd.DataFrame(sum(p.map(nos,range(1,9)),[])); G=R.groupby('m',sort=False).agg(AP=('AP','mean'),share=('share','mean'),reached=('reached','sum'),role=('role','sum'))
    R.to_csv(f'results/{k}.csv',index=False); print(G.round(3).to_string())
