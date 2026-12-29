"""python ev2.py : planted groups (graph network, ATHITD) and ATHITD on set 2, real minus shuffled"""
import sys; sys.path.insert(0,'/mnt/project-files/thesis/article_C/revision'); from common import *; from evalc import *; from extra import boot_mean,T,A
import os; from multiprocessing import Pool
def gnn(c):   # results are kept per cohort and network, because the 340 MB embeddings were deleted after use
    o=[]; I='/root/pc/in/'; tr=pd.read_csv(I+f'truth{c}.csv',dtype={'user':str}); w=windows(pd.read_csv(I+f'cohort{c}_edges.csv.gz',dtype={'user':str,'pc':str})); d=(w.day-w.day.min()).to_numpy(); us=w.user.to_numpy(str); cf=pd.read_csv(I+f'cohort{c}_confirmed_incidents.csv',dtype={'user':str}); g0=w.day.min(); yc=pd.MultiIndex.from_arrays([d+g0,us]).isin(pd.MultiIndex.from_frame(cf[['day','user']])); od=np.lexsort((d,us)); ds,uu,yc=d[od],us[od],yc[od]; ca=(ds>=150)&(ds<175); ev=ds>=200; assert yc[ca].sum()==len(cf)
    size=pd.Series(tr['size'].to_numpy(),index=pd.MultiIndex.from_arrays([tr.day-g0,tr.user])); sz=size.reindex(pd.MultiIndex.from_arrays([ds[ev],uu[ev]])).fillna(0).to_numpy(); assert (sz>0).sum()==len(tr)
    for m,f in (('gnn','/root/pc/{}%d.npy'%c),('athitd','/root/pc/ap{}%d_5.npz'%c)):
        for v in('real','shuf'):
            p=f.format(v); keep=f'/root/pc/pl_{m}_{v}{c}.csv'
            if os.path.exists(keep): o.append(pd.read_csv(keep)); continue
            if not os.path.exists(p): continue
            if m=='gnn': E=np.load(p)[od]; s=M.probe(E[ca].astype(float),yc[ca].astype(int),E[ev].astype(float))
            else: q=np.load(p); assert (q['day']==ds[ev]).all(); s=q['P']
            h=top(ds[ev],uu[ev],s); y=sz>0; k=pd.DataFrame(dict(user=uu[ev][y],size=sz[y],hit=100.*h[y])).groupby(['user','size']).hit.mean().reset_index(); k=k.assign(cohort=c,net=m,v=v,AP=ap(y,rk(ds[ev],s))); k.to_csv(keep,index=False); o.append(k)
    return pd.concat(o) if o else None
def s2(c):
    p=f'/root/pc/as{c}_5.npz'
    if not os.path.exists(p): return None
    z=dict(np.load(f'/root/rc/s2/r{c}.npz')); d,u,y,kind,rc=truth(z,c-1,T,A); m=kind!=MAINX; k=y&m; S=lambda v:sup(rk(d,v)); o=[]
    for v,f in(('real',f'/root/gb/athitd_{c}_5.npz'),('shuf',p)):
        q=np.load(f); assert (q['day']==z['day']).all() and (q['user'].astype(str)==z['user'].astype(str)).all()
        for n,s in(('P',S(q['P'])),('P+A+V',S(q['P'])+S(q['A'])+S(z['V']))): h=top(d,u,s); o.append((100.*pd.Series(h[k]).groupby(u[k]).mean()).rename('hit').rename_axis('user').reset_index().assign(cohort=c,v=v,sig=n,AP=ap(y[m],rk(d,s)[m])))
    return pd.concat(o)
if __name__=='__main__':
    with Pool(4) as p: G=p.map(gnn,range(1,9)); Z=p.map(s2,range(1,9))
    def show(q,by):
        w=q.pivot_table(index=['cohort','user'],columns='v',values='hit'); e=(w.real-w.shuf); print(by,len(w),w.mean().round(1).to_dict(),'diff',np.round(boot_mean(e),2),'AP',q.groupby('v').AP.mean().round(3).to_dict())
    G=pd.concat([x for x in G if x is not None]); G.to_csv('/root/pc/planted.csv',index=False)
    for n,q in G.groupby('net'):
        show(q,n+' planted, all')
        for z_,r in q.groupby('size'): show(r,f'{n} size {z_:g}')
    Z=[x for x in Z if x is not None]
    if Z:
        Z=pd.concat(Z); Z.to_csv('/root/pc/athitd_set2.csv',index=False); [show(q,'athitd set2 '+n) for n,q in Z.groupby('sig')]
