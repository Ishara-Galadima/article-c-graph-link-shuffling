"""All cells for one set. python summ.py DIR(r*.npz) KEYDIR OUT.csv [cohorts]"""
import sys; from evalc import *; from multiprocessing import Pool
D,K,O=sys.argv[1:4]; CO=[int(x) for x in sys.argv[4].split(',')] if len(sys.argv)>4 else list(range(1,9)); T,A=[pd.read_csv(K+'/'+f,dtype={'user':str}) for f in('SEALED_malicious_days.csv','SEALED_changed_accounts.csv')]
KEY=('Counts','Graph','Full','Graph rewired','G no learned','Graph+H','G no state')
def cells(z,d):
    S=lambda n:sup(rk(d,z[n])); V=S('V'); Z=S('Personal z') if 'Personal z' in z else None
    for n in [k[:-2] for k in z if k.endswith('|P')]:
        P,a=S(n+'|P'),S(n+'|A'); yield n+' | P',P; yield n+' | A',a; yield n+' | P+A',P+a; yield n+' | P+A+V',P+a+V; 
        if n in KEY: yield n+' | P+V',P+V; yield n+' | A+V',a+V
        if Z is not None and n in KEY: yield n+' | P+A+own',P+a+Z
        for m in('GBT','RF','MLP','P1','P2','Pshuffled'):
            if f'{n}|{m}' in z: q=S(f'{n}|{m}'); yield f'{n} | {m}',q; yield f'{n} | {m}+A+V',q+a+V
    for n in z:
        if n not in('day','user','y') and '|' not in n: yield n,S(n)
def job(c):
    z=dict(np.load(f'{D}/r{c}.npz')); d,u,y,kind,rc=truth(z,c-1,T,A); m=kind!=MAINX; o=[]; from sklearn.metrics import roc_auc_score as auc
    for n,s in cells(z,d):
        q=rk(d,s)[m]; w=work(d,u,y,kind,rc,s); w.update(cohort=c,m=n,AP=ap(y[m],q),AUC=auc(y[m],q),first=' '.join(map(str,w['first']))); f=top(d,u,s); k=y&m
        for t in np.unique(kind[k]): j=k&(kind==t); w['t_'+t[:2]]=100*pd.Series(f[j]).groupby(u[j]).mean().mean()
        o.append(w)
    return o
if __name__=='__main__':
    with Pool(2) as p: R=pd.DataFrame(sum(p.map(job,CO),[]))
    R.to_csv(O,index=False); pd.set_option('display.width',220); G=R.groupby('m',sort=False).agg(AP=('AP','mean'),AUC=('AUC','mean'),share=('share','mean'),reached=('reached','sum'),prec=('precision','mean'),recall=('recall','mean'),fday=('false_day','mean'),role=('role','sum'),per=('per_insider','mean'),slow=('slow','mean')); print(G.round(3).to_string())
