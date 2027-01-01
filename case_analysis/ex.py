import sys; sys.path.insert(0,'/mnt/project-files/thesis/article_C/revision'); from common import *
C=pd.read_csv('/root/w/CG/cases4.csv'); K='/mnt/project-files/thesis/ro2_published/run1/'
from multiprocessing import Pool
def f(c):
    _,g,_,_=source(f'sim:{K[:-1]}:{c}'); s=rewire(g); g=g.reset_index(drop=True); o=[]
    CH=[x for x in g.columns if x.startswith('n_')]
    if c==2: print(g.shape,(g[['user','day','work']+CH].values==s[['user','day','work']+CH].values).all(), all(np.array_equal(np.sort(a),np.sort(b)) for a,b in [(g.pc.to_numpy(str),s.pc.to_numpy(str))]))
    for r in C[C.c==c].itertuples():
        D=[int(r.fr)+ORIGIN,int(r.d0)+ORIGIN]
        for d in dict.fromkeys(D):
            for t,h in(('real',g),('shuf',s)):
                x=h[(h.user==r.name)&(h.day==d)]; own=h[(h.user==r.name)&(h.day<ORIGIN+150)].pc.nunique(); new=~x.pc.isin(h[(h.user==r.name)&(h.day<d)].pc); us=[h[(h.pc==p)&(h.day==d)].user.nunique() for p in x.pc]
                o.append((r.kind,r.name,d-ORIGIN,t,x[['pc','work']+CH].assign(new=new,users=us,ownpcs=own).to_string()))
    return o
with Pool(2) as p:
    for q in p.map(f,[2,5]):
        for a in q: print(*a[:4]); print(a[4])
