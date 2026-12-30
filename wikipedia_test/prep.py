import numpy as np, sys
u=[];i=[];t=[];y=[];X=[]
with open('/root/wk/raw/wikipedia.csv') as f:
    next(f)
    for l in f:
        p=l.rstrip().split(','); u.append(int(p[0])); i.append(int(p[1])); t.append(float(p[2])); y.append(int(p[3])); X.append(np.array(p[4:],dtype='float32'))
u,i,t,y=map(np.array,(u,i,t,y)); X=np.stack(X)
np.savez('/root/wk/wiki.npz',u=u,i=i,t=t,y=y,X=X)
d=(t//86400).astype(int); print(X.shape,u.max()+1,i.max()+1,'days',d.max()+1,'sorted',(np.diff(t)>=0).all(),'pos',y.sum(),'pos users',len(np.unique(u[y==1])))
c=np.cumsum(np.bincount(d))/len(d); p=np.bincount(d,y).astype(int); print('cum edits',c.round(2)); print('pos/day',p); 
k=np.array([len(np.unique(u[d==q])) for q in range(d.max()+1)]); print('users/day',k)
last=np.array([ (t[(u==v)]>t[(u==v)&(y==1)][0]).sum() for v in np.unique(u[y==1])]); print('edits after ban label',np.bincount(np.minimum(last,5)))
_,n=np.unique(np.stack([u,i]),axis=1,return_counts=True); print('distinct pairs',len(n),'repeat share',1-len(n)/len(u))
