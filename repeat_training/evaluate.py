"""Run once, after all 128 networks are scored."""
import sys; sys.path.insert(0,'/mnt/project-files/thesis/article_C/revision'); from evalc import *; import json,os
from concurrent.futures import ProcessPoolExecutor
R='/mnt/project-files/thesis/'; K={2:R+'ro2_published/run1/',3:R+'article_C/revision/set3_data/'}; TA={t:[pd.read_csv(K[t]+f,dtype={'user':str}) for f in('SEALED_malicious_days.csv','SEALED_changed_accounts.csv')] for t in K}
def one(a):
    t,c=a; b=np.load(f'/root/rc/s{t}/r{c}.npz'); z={'day':b['day'],'user':b['user']}; d,u,y,kind,_=truth(z,c-1,*TA[t]); k=y&(kind!=MAINX); V=sup(rk(d,b['V'])); o=[]
    def sh(p,q): f=top(d,u,sup(rk(d,p))+sup(rk(d,q))+V); return 100*pd.Series(f[k]).groupby(u[k]).mean()
    ty=pd.Series(kind[k]).groupby(u[k]).first(); src={0:{'real':(b['Graph|P'],b['Graph|A']),'shuffled':(b['G rewired learned|P'],b['G rewired learned|A'])}}
    for s in range(1,5):
        n=np.load(f'{R}article_C/repeat_training/scores/s{t}_t{s}_c{c}.npz'); assert (n['day']==b['day']).all() and (n['users'][n['ucode']]==b['user'].astype(str)).all(); src[s]={v:(n[v+'|P'],n[v+'|A']) for v in('real','shuffled')}
    for s,q in src.items(): o.append(pd.DataFrame({'real':sh(*q['real']),'shuffled':sh(*q['shuffled']),'type':ty}).assign(set=t,cohort=c,training=s))
    return pd.concat(o).rename_axis('employee').reset_index()
def boot(X,B=10000,seed=1):
    """X: list of cohorts, each employees x trainings of differences. Cohorts, employees, trainings."""
    r=np.random.default_rng(seed); n=X[0].shape[1]; o=np.empty(B)
    for b in range(B): s=r.integers(0,n,n); o[b]=np.mean([X[i][r.integers(0,len(X[i]),len(X[i]))][:,s].mean() for i in r.integers(0,len(X),len(X))])
    return np.percentile(o,[.5,99.5])
if __name__=='__main__':
    O=os.path.dirname(os.path.abspath(__file__))+'/'; assert not os.path.exists(O+'RESULT.txt')
    with ProcessPoolExecutor(4) as p: D=pd.concat(p.map(one,[(t,c) for t in(3,2) for c in range(1,9)]))
    D.to_csv(O+'shares.csv',index=False); D['diff']=D.real-D.shuffled; L=[]
    for t in(3,2):
        A=D[D.set==t]; m=A.groupby(['training','cohort'])[['real','shuffled','diff']].mean().groupby('training').mean(); L.append(f'SET {t}: {A.employee.groupby([A.cohort,A.employee]).ngroups} insiders; training 0 = original\n'+m.round(2).to_string())
        for nm,q in(('four new trainings',A[A.training>0]),('all five',A)):
            X=[g.pivot(index='employee',columns='training',values='diff').to_numpy() for _,g in q.groupby('cohort')]; lo,hi=boot(X); e=np.mean([x.mean() for x in X]); mm=m.loc[sorted(q.training.unique())]
            L.append(f"{'PRIMARY ' if t==3 and nm[0]=='f' else ''}{nm}: real {mm.real.mean():.1f}, shuffled {mm.shuffled.mean():.1f}, difference {e:+.2f} ({lo:.2f} to {hi:.2f}) -> {'irrelevant' if lo>-5 and hi<5 else 'useful' if lo>0 else 'undecided'}; SD between trainings: real {mm.real.std():.2f}, shuffled {mm.shuffled.std():.2f}, difference {mm['diff'].std():.2f}")
        L.append(A[A.training>0].groupby('type')[['real','shuffled','diff']].mean().round(1).to_string()+'\n')
    open(O+'RESULT.txt','w').write('\n'.join(L)); print('\n'.join(L))
