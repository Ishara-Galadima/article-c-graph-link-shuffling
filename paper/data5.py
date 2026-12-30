"""Data for Figures 4 and 5. One insider per type of set 2: the one whose share with REAL links is the median of its type (fixed rule, no choice by eye)."""
import sys,json; sys.path.insert(0,'/mnt/project-files/thesis/article_C/revision'); from common import *; from evalc import *; from extra import T,A
def score(z,v): 
    d=z['day']; return sum(sup(rk(d,z[f'{v}|{k}'])) for k in 'PA')+sup(rk(d,z['V']))
rows=[];keep={}
for c in range(1,9):
    f=np.load(f'/root/rc/s2/r{c}.npz'); z={k:f[k] for k in('day','user','Graph|P','Graph|A','G rewired learned|P','G rewired learned|A','V')}; d,u,y,kind,rc=truth(z,c-1,T,A); r={v:rk(d,score(z,n)) for v,n in(('real','Graph'),('shuf','G rewired learned'))}
    q=(y)&(kind!=MAINX)
    n=pd.Series(1,d).groupby(level=0).sum(); N=n.reindex(d).to_numpy()
    pos={v:((1-r[v])*600 if False else pd.Series(score(z,m)).groupby(d).rank(ascending=False,method='first').to_numpy()) for v,m in(('real','Graph'),('shuf','G rewired learned'))}
    for w in np.unique(u[q]):
        k=(u==w); m=k&q; rows.append((c,w,kind[m][0],(pos['real'][m]<=20).mean(),(pos['shuf'][m]<=20).mean())); keep[c,w]=(d[k],pos['real'][k],pos['shuf'][k],m[k])
R=pd.DataFrame(rows,columns=['c','u','kind','real','shuf']); print(R.groupby('kind')[['real','shuf']].mean(),len(R)); out={}
for t,g in R.groupby('kind'):
    g=g.sort_values(['real','c','u']); x=g.iloc[len(g)//2]; a=keep[x.c,x.u]; o=np.argsort(a[0]); out[str(t)]=dict(day=a[0][o].tolist(),real=a[1][o].tolist(),shuf=a[2][o].tolist(),bad=a[3][o].astype(int).tolist(),share=[x.real,x.shuf])
json.dump(out,open('traces.json','w'),default=float); R.to_csv('shares_set2.csv',index=False)
z=np.load; H={}
for n in('tgn','att','mem'):
    for v in('real','shuf'):
        q=np.concatenate([(lambda a:(a['sp']-a['sn'])[~a['same']])(np.load(f'/root/wk/runs/{n}_{v}_{k}.npz')) for k in((1,2,3,4,5) if n=='tgn' else (1,2,3))]); h,e=np.histogram(np.clip(q,-8,12),bins=np.linspace(-8,12,41),density=True); H[f'{n}_{v}']=h.tolist()
H['edges']=e.tolist(); json.dump(H,open('margins.json','w'))
