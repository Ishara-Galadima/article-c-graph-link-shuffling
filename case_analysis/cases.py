"""Case reconstruction for Article C: same four insiders as Fig. of daily ranks (median share per type, fixed rule). Descriptive only."""
import sys,json; sys.path.insert(0,'/mnt/project-files/thesis/article_C/revision'); from common import *; from evalc import *; from extra import T,A
def score(z,v): 
    d=z['day']; return sum(sup(rk(d,z[f'{v}|{k}'])) for k in 'PA')+sup(rk(d,z['V']))
rows=[];keep={}
for c in range(1,9):
    f=np.load(f'/root/rc/s2/r{c}.npz'); z={k:f[k] for k in('day','user','Graph|P','Graph|A','G rewired learned|P','G rewired learned|A','V')}; d,u,y,kind,rc=truth(z,c-1,T,A); q=y&(kind!=MAINX); nm=z['user'].astype(str)
    pos={v:pd.Series(score(z,m)).groupby(d).rank(ascending=False,method='first').to_numpy() for v,m in(('real','Graph'),('shuf','G rewired learned'))}
    for w in np.unique(u[q]):
        m=(u==w)&q; o=np.argsort(d[m]); dd=d[m][o]; a=pos['real'][m][o]<=20; b=pos['shuf'][m][o]<=20
        rows.append(dict(c=c,u=w,name=nm[m][0],kind=kind[m][0],n=len(dd),real=a.mean(),shuf=b.mean(),hr=int(a.sum()),hs=int(b.sum()),both=int((a&b).sum()),neither=int((~a&~b).sum()),d0=int(dd[0]),dn=int(dd[-1]),fr=int(dd[a][0]) if a.any() else None,fs=int(dd[b][0]) if b.any() else None)); keep[c,w]=(dd,pos['real'][m][o],pos['shuf'][m][o])
R=pd.DataFrame(rows); R['lr']=R.fr-R.d0; R['ls']=R.fs-R.d0; R.to_csv('/root/w/CG/cases_all.csv',index=False)
print(R.groupby('kind').agg(N=('u','size'),days=('n','sum'),dm=('n','median'),real=('real','mean'),shuf=('shuf','mean'),reachr=('hr',lambda x:(x>0).sum()),reachs=('hs',lambda x:(x>0).sum()),hr=('hr','sum'),hs=('hs','sum'),both=('both','sum'),nei=('neither','sum'),lr=('lr','median'),ls=('ls','median')).round(3).to_string())
print('all',R.n.sum(),R.hr.sum(),R.hs.sum(),R.both.sum(),R.neither.sum(),(R.hr>0).sum(),(R.hs>0).sum())
S=[]
for t,g in R.groupby('kind'):
    x=g.sort_values(['real','c','u']).iloc[len(g)//2]; S.append(x)
S=pd.DataFrame(S); print(S.to_string()); S.to_csv('/root/w/CG/cases4.csv',index=False)
