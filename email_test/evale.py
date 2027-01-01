import numpy as np,pandas as pd,json,warnings; warnings.filterwarnings('ignore')
R='/root/em/runs/test_'; z=np.load('/root/em/test.npz'); u,t,y,E=z['u'],z['t'],z['y'],z['ev']; day=t//86400; a=day>=300; kind={(e[0],e[1]):e[4] for e in E}
c=pd.DataFrame(dict(u=u,d=day)).groupby(['u','d']).size().rename('c').reset_index(); c['l']=np.log1p(c.c); q=c.groupby('u').l; n=q.cumcount(); mu=(q.cumsum()-c.l)/n.clip(1); sd=np.sqrt((((c.l**2).groupby(c.u).cumsum()-c.l**2)/n.clip(1)-mu**2).clip(0)).clip(.25); c['z']=np.where(n>=10,(c.l-mu)/sd,0)
g=pd.DataFrame(dict(u=u[a],d=day[a],y=y[a])); D=sorted({e[0] for e in E})
def case(s):    # rows: day, kind, auc, top5, top10, one per case
    L=[]
    for d,x in s[s.d.isin(D)].groupby('d'):
        o=x[x.y==0].s.to_numpy()
        for w,v in zip(x.u[x.y>0],x.s[x.y>0]): L.append((d,kind[d,w],100*((o<v).mean()+.5*(o==v).mean()),100*((x.s>v).sum()<5),100*((x.s>v).sum()<10)))
    return np.array(L,float)
b=g.groupby(['u','d']).y.max().reset_index().merge(c,on=['u','d']); O={'count':case(b.assign(s=b.z))}; lk={}
for v in('real','shuf'):
    for k in range(1,6):
        r=np.load(f'{R}{v}_{k}.npz'); m=~r['same']&(day[a]>=360)&(y[a]==0); lk[v,k]=100*((r['sp']>r['sn'])+.5*(r['sp']==r['sn']))[m].mean(); g['x']=np.logaddexp(0,-r['sp']); s=g.groupby(['u','d']).agg(s=('x','sum'),y=('y','max')).reset_index(); O[v,k]=case(s)
C=O['count']; days=np.unique(C[:,0]); I=[np.flatnonzero(C[:,0]==d) for d in days]; res={}; print('cases',len(C),'days',len(days),'kinds',np.bincount(C[:,1].astype(int)))
def comp(nm,A,B,col,sel=None):
    X=np.stack([O[k][:,col] for k in A]); Y=np.stack([O[k][:,col] for k in B]); w0=np.ones(len(C),bool) if sel is None else C[:,1]==sel; r=np.random.default_rng(12); d=[]
    for _ in range(4000):
        j=np.concatenate([I[q] for q in r.integers(0,len(I),len(I))]); j=j[w0[j]]; p=r.integers(0,len(A),len(A)); e=X[p][:,j].mean(); d.append(e-(Y[p] if len(A)==len(B) else Y)[:,j].mean())
    e=X[:,w0].mean()-Y[:,w0].mean(); lo,hi=np.percentile(d,[.5,99.5]); rule='irrelevant' if lo>-5 and hi<5 else 'useful' if lo>0 else 'undecided'; res[nm]=dict(a=X[:,w0].mean(),b=Y[:,w0].mean(),d=e,lo=lo,hi=hi,rule=rule); print(f'{nm}: {X[:,w0].mean():.1f} v {Y[:,w0].mean():.1f}: {e:+.1f} ({lo:.1f} to {hi:.1f}) {rule}',X[:,w0].mean(1).round(1),Y[:,w0].mean(1).round(1))
Q=lambda v:[(v,k) for k in range(1,6)]
for col,nm in((2,'AUC'),(3,'top 5'),(4,'top 10')):
    comp(nm+', real v shuffled',Q('real'),Q('shuf'),col); comp(nm+', real v counts',Q('real'),['count'],col); comp(nm+', shuffled v counts',Q('shuf'),['count'],col)
    for s in(0,1): comp(f'{nm}, kind {s}, real v shuffled',Q('real'),Q('shuf'),col,s)
print('recipient task real',[round(lk['real',k],1) for k in range(1,6)],'shuffled',[round(lk['shuf',k],1) for k in range(1,6)]); res['link']={v:[float(lk[v,k]) for k in range(1,6)] for v in('real','shuf')}; json.dump(res,open('/mnt/project-files/thesis/article_C/email_test/results.json','w'),indent=1,default=float)
