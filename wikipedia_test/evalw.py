import numpy as np, os, json, warnings; warnings.filterwarnings('ignore'); from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from multiprocessing import Pool
R='/root/wk/runs/'; z=np.load('/root/wk/wiki.npz'); u0,t0,y0,X0=z['u'],z['t'],z['y'],z['X']; day0=(t0//86400).astype(int); ev=day0>=15; u,t,y,X,day=u0[ev],t0[ev],y0[ev],X0[ev],day0[ev]
prev={};pd_={};la={};C=np.zeros((len(u0),3))
for k,(a,d,s) in enumerate(zip(u0,day0,t0)):
    C[k]=np.log1p([prev.get(a,0),pd_.get((a,d),0),s-la.get(a,s-2.7e6)]); prev[a]=prev.get(a,0)+1; pd_[a,d]=pd_.get((a,d),0)+1; la[a]=s
C=C[ev]; us,ui=np.unique(u,return_inverse=True); fold=np.random.default_rng(5).permutation(len(us))%10; f=fold[ui]
def cv(F):
    s=np.zeros(len(u))
    for k in range(10):
        a=f!=k; sc=StandardScaler().fit(F[a]); m=LogisticRegression(C=.01,class_weight='balanced',max_iter=300).fit(sc.transform(F[a]),y[a]); s[~a]=m.decision_function(sc.transform(F[~a]))
    return s
pos=np.flatnonzero(y==1); pu=ui[pos]; neg=y==0; nn=np.bincount(ui[neg],minlength=len(us)).astype(float)
def below(s):   # for each ban: how many ordinary edits of each user score lower (ties half)
    o=np.argsort(s[neg],kind='stable'); v=s[neg][o]; w=ui[neg][o]; M=np.zeros((len(pos),len(us)),'float32')
    for a,p in enumerate(pos): lo,hi=np.searchsorted(v,s[p],'left'),np.searchsorted(v,s[p],'right'); M[a]=np.bincount(w[:lo],minlength=len(us))+.5*np.bincount(w[lo:hi],minlength=len(us))
    return M
def reach(s): 
    k=day*100000+ui; q,inv=np.unique(k,return_inverse=True); m=np.full(len(q),-1e9); np.maximum.at(m,inv,s); L=set()
    for d in np.unique(q//100000): j=np.flatnonzero(q//100000==d); L|=set(q[j[np.argsort(-m[j],kind='stable')[:20]]])
    return np.array([k[p] in L for p in pos],float)
def job(a):
    n,F=a
    if isinstance(F,str):
        r=np.load(F[:-1] if F.endswith('+') else F); H=r['H']; H=np.hstack([H,X,C]) if F.endswith('+') else H
    else: H=F
    s=cv(H); o=dict(n=n,M=below(s),reach=reach(s))
    if isinstance(F,str) and not F.endswith('+'): k=~r['same']; w=(r['sp']>r['sn'])+.5*(r['sp']==r['sn']); o['ln']=np.bincount(ui[k],w[k],len(us)); o['ld']=np.bincount(ui[k],minlength=len(us)).astype(float)
    return o
if __name__=='__main__':
    S=dict(tgn=5,att=3,mem=3); J=[('text',X),('counts',C),('text+counts',np.hstack([X,C]))]+[(f'{n}|{v}|{k}{p}',f'{R}{n}_{v}_{k}.npz{p}') for n in S for v in('real','shuf') for k in range(1,S[n]+1) for p in(('','+') if n=='tgn' else ('',))]
    with Pool(4) as p: O={o['n']:o for o in p.map(job,J,chunksize=1)}
    auc=lambda M,w:100*(w[pu]@(M@w))/(w[pu].sum()*(nn@w)); one=np.ones(len(us)); rng=np.random.default_rng(11); B=4000; W=[np.bincount(rng.integers(0,len(us),len(us)),minlength=len(us)).astype(float) for _ in range(B)]; res={}
    def comp(name,a,b,kind):
        g={'auc':lambda o,w:auc(o['M'],w),'reach':lambda o,w:100*(w[pu]@o['reach'])/w[pu].sum(),'link':lambda o,w:100*(w@o['ln'])/(w@o['ld'])}[kind]; r=np.random.default_rng(12)
        x=[g(O[k],one) for k in a]; q=[g(O[k],one) for k in b]; d=[]
        for w in W:
            if len(a)==len(b): s=r.integers(0,len(a),len(a)); d.append(np.mean([g(O[a[k]],w)-g(O[b[k]],w) for k in s]))
            else: d.append(np.mean([g(O[a[k]],w) for k in r.integers(0,len(a),len(a))])-np.mean([g(O[k],w) for k in b]))
        lo,hi=np.percentile(d,[.5,99.5]); e=np.mean(x)-np.mean(q); res[name+' '+kind]=dict(a=np.mean(x),b=np.mean(q),d=e,lo=lo,hi=hi,rule='irrelevant' if lo>-5 and hi<5 else 'useful' if lo>0 else 'undecided',seeds=[np.round(x,1).tolist(),np.round(q,1).tolist()]); print(name,kind,f'{np.mean(x):.1f} v {np.mean(q):.1f}: {e:+.1f} ({lo:.1f} to {hi:.1f})',res[name+' '+kind]['rule'],res[name+' '+kind]['seeds'],flush=True)
    K=lambda n,v,p='':[f'{n}|{v}|{k}{p}' for k in range(1,S[n]+1)]
    print('bans',len(pos),'users',len(us),'edits',len(u))
    for n in S: comp(n+': real v shuffled',K(n,'real'),K(n,'shuf'),'auc'); comp(n+': real v shuffled',K(n,'real'),K(n,'shuf'),'link')
    comp('tgn: real v shuffled',K('tgn','real'),K('tgn','shuf'),'reach'); comp('tgn with text and counts: real v shuffled',K('tgn','real','+'),K('tgn','shuf','+'),'auc'); comp('tgn with text and counts: real v shuffled',K('tgn','real','+'),K('tgn','shuf','+'),'reach')
    for b in('text','counts','text+counts'): comp('tgn real v '+b,K('tgn','real'),[b],'auc')
    comp('tgn with all v text+counts',K('tgn','real','+'),['text+counts'],'auc')
    json.dump(res,open('/mnt/project-files/thesis/article_C/wikipedia_test/results.json','w'),indent=1,default=float)
