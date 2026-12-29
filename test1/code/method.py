"""RO1 scoring and RO2 reference updating, as chosen on development data (../ro12_improve/DEV_RULES.md). All inputs sorted by employee, then day.
RO1 score  = surprise(probe) + surprise(reconstruction error) + surprise(peer-adjusted deviation)
RO2 score  = surprise(probe) + surprise(reconstruction error) + surprise(deviation from the personal reference), one version per update rule.
surprise   = -log(1 - rank among that day's employees)."""
import numpy as np,pandas as pd,torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
RULES={'Frozen':('frozen',0,0,0,0),'EMA.02':('ema',.02,0,0,0),'EMA.1':('ema',.1,0,0,0),'SABM':('sabm',.1,1,2.5,0),'New':('gated',.1,.5,.8,1.)}
def surprise(d,s):
    g=pd.Series(s).groupby(d); return -np.log(np.clip(1-(g.rank(method='average')/g.transform('size')).to_numpy()+.5/600,1e-9,1))
def probe(Xc,yc,Xe):
    s=StandardScaler().fit(Xc); return LogisticRegression(C=1,max_iter=3000).fit(s.transform(Xc),yc).decision_function(s.transform(Xe))
def reconstruction(X,train,ev,seed=42):
    s=StandardScaler().fit(X[train]); a=torch.from_numpy(np.clip(s.transform(X),-10,10).astype('float32')); torch.manual_seed(seed); A=torch.nn; n=X.shape[1]; h,b=min(128,max(8,n)),min(32,max(2,n//3))
    m=A.Sequential(A.Linear(n,h),A.GELU(),A.Linear(h,b),A.Linear(b,h),A.GELU(),A.Linear(h,n)); o=torch.optim.AdamW(m.parameters(),lr=.001); ids=torch.from_numpy(np.flatnonzero(train))
    for _ in range(10):
        for i in ids[torch.randperm(len(ids))].split(512): o.zero_grad(); (m(a[i])-a[i]).square().mean().backward(); o.step()
    a=a[torch.from_numpy(np.flatnonzero(ev))]
    with torch.no_grad(): return torch.cat([(m(q)-q).square().mean(1) for q in a.split(8192)]).numpy()
def peer_adjusted(l,d,ui,role):
    """Deviation from the employee's own strictly earlier days, minus the same-day median deviation of the same role (all employees when under 5)."""
    g=pd.DataFrame(l).groupby(ui); n=g.cumcount().to_numpy(); m=np.maximum(n,1)[:,None]; mu=(g.cumsum().to_numpy()-l)/m; v=(pd.DataFrame(l*l).groupby(ui).cumsum().to_numpy()-l*l)/m-mu**2
    Z=(l-mu)/np.maximum(np.sqrt(np.maximum(v,0)),.25); Z[n<20]=0; F=pd.DataFrame(Z); q=F.groupby([d,role]); med=np.where((q[0].transform('size').to_numpy()>=5)[:,None],q.transform('median').to_numpy(),F.groupby(d).transform('median').to_numpy()); return (np.maximum(0,Z-med)**2).sum(1)
def references(l,d,ui):
    """Every rule starts from days 0-149, scores a day first and updates afterwards. Returns the squared upward deviation."""
    n=ui.max()+1; r=d<150; c=np.bincount(ui[r],minlength=n)[:,None]; mean=np.zeros((n,5)); np.add.at(mean,ui[r],l[r]); mean/=np.maximum(c,1); sq=np.zeros((n,5)); np.add.at(sq,ui[r],l[r]**2); var=np.maximum(sq/np.maximum(c,1)-mean**2,0); new=c[:,0]<20; mean[new]=l[r].mean(0); var[new]=l[r].var(0); sa=np.maximum(np.sqrt(var),.25)
    days=[np.flatnonzero(d==q) for q in range(150,d.max()+1)]; out={}
    for name,(kind,a,lo,hi,B) in RULES.items():
        m,v,Z,e1,e2=mean.copy(),var.copy(),np.zeros_like(l),np.zeros((n,5)),np.ones((n,5))
        for j in days:
            if not len(j): continue
            i=ui[j]; s=np.maximum(np.sqrt(v[i]),.25); dl=l[j]-m[i]; z=dl/s; Z[j]=z
            if kind=='gated':   # follow a shift only when it is consistent from day to day, by at most one standard deviation in all
                e1[i]+=.1*(z-e1[i]); e2[i]+=.1*(z*z-e2[i]); w=np.clip((e1[i]**2/np.maximum(e2[i],1e-9)-lo)/(hi-lo),0,1); m[i]+=a*w*np.clip(dl,-s,s); m[i]=np.clip(m[i],mean[i]-B*sa[i],mean[i]+B*sa[i])
            elif kind!='frozen':
                if kind=='sabm': w=np.clip((hi-np.sqrt((np.maximum(0,z)**2).mean(1)))/(hi-lo),0,1)[:,None]; dl=np.clip(dl,-s,s)
                else: w=np.ones((len(j),1))
                m[i]+=a*w*dl; v[i]=(1-a*w)*(v[i]+a*w*dl**2)
        out[name]=(np.maximum(0,Z)**2).sum(1)
    return out
def scores(d,user,x,full,role,train,y):
    full=full.astype('float32'); l=np.log1p(x); ui=np.unique(user,return_inverse=True)[1]; cal=(d>=150)&(d<175); ev=d>=200; D=d[ev]; S=lambda s:surprise(D,s); out=dict(day=D,user=user[ev])
    I={'Counts':None,'Graph':np.r_[0:98],'History':np.r_[0:124],'Full':np.r_[0:131]}; peer=S(peer_adjusted(l,d,ui,role)[ev])
    for n,ix in I.items():
        X=l.astype('float32') if ix is None else full[:,ix]; p=S(probe(X[cal].astype(float),y[cal],X[ev].astype(float))); r=S(reconstruction(X,train,ev)); out[n+'|P'],out[n+'|P+R'],out[n+'|P+R+C']=p,p+r,p+r+peer
    for n,e in references(l,d,ui).items(): out['Ref|'+n]=out['Full|P+R']+S(e[ev])
    return out
