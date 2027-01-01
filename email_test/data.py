"""python data.py SPLIT SEED : account takeovers in the real email log. SPLIT dev (days 300-359) or test (days 360-525). A colleague B sends all own mail of the day from the account of A. Kinds in turn: 0 any account, 1 the account of somebody with whom B exchanged mail on days 0-299."""
import numpy as np,gzip,sys
a=np.loadtxt(gzip.open('/root/em/email-Eu-core-temporal.txt.gz')).astype(int); a=a[np.argsort(a[:,2],kind='stable')]; a=a[a[:,2]//86400<526]; u,v,t=a.T.copy(); day=t//86400
lo,hi=dict(dev=(300,360),test=(360,526))[sys.argv[1]]; r=np.random.default_rng(int(sys.argv[2])); N=int(max(u.max(),v.max()))+1
known=np.flatnonzero(np.bincount(u[day<300],minlength=N)>=20); y=np.zeros(len(u),'int8'); orig=u.copy(); ev=[]; used=set(); con={}
for p,q in zip(u[day<300],v[day<300]): con.setdefault(p,set()).add(q); con.setdefault(q,set()).add(p)
kn=set(known.tolist())
for d in range(lo,hi):
    k=np.flatnonzero(day==d); s,c=np.unique(orig[k],return_counts=True)
    if len(s)<50: continue
    for b in r.permutation(s[(c>=3)&np.isin(s,known)])[:3]:
        if (int(b),d) in used: continue
        kind=len(ev)%2; C=known if kind==0 else np.array(sorted(con.get(b,set())&kn-{b}))
        if not len(C): continue
        for _ in range(1000):
            x=int(r.choice(C))
            if x!=b and (x,d) not in used and not ((orig[k]==b)&(v[k]==x)).any(): break
        else: continue
        used|={(x,d),(int(b),d)}; m=k[orig[k]==b]; u[m]=x; y[m]=1; ev.append((d,x,int(b),len(m),kind))
np.savez(f'/root/em/{sys.argv[1]}.npz',u=u,v=v,t=t,y=y,ev=np.array(ev),N=N); print(len(ev),'takeovers; mails moved',y.sum(),'of',(np.isin(day,range(lo,hi))).sum())
