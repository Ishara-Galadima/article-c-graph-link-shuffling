"""RO1 and RO2 confirmation test, evaluation. Run once, after the score files are locked. Usage: python evaluate_test.py SCORES_DIR SEALED_DIR OUT_DIR"""
import sys; from pathlib import Path; import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score as AP,roc_auc_score as AUC
S,K,O=map(Path,sys.argv[1:]); O.mkdir(parents=True); g=np.random.default_rng(20261225); Q=20
T=pd.read_csv(K/'SEALED_malicious_days.csv',dtype={'user':str}); A=pd.read_csv(K/'SEALED_changed_accounts.csv',dtype={'user':str}); W=pd.read_csv(K/'SEALED_ramp_days.csv',dtype={'user':str}); MAIN=['K1_leaver_removable','K2_colleague_machines','U1_cloud_upload','U2_mail_forwarding']; SLOW='S1_slow_poisoning'
acc,role,main=[],[],[]
for c in range(8):
    z=np.load(S/f'c{c+1}.npz'); d,u=z['day'],z['user'].astype(str); names=[k for k in z.files if k not in('day','user')]; t=T[T.cohort==c]; a=A[A.cohort==c]; ix=pd.MultiIndex.from_arrays([d,u]); y=ix.isin(pd.MultiIndex.from_arrays([t.day,t.user])); assert y.sum()==len(t[t.day>=200].drop_duplicates(['day','user']))
    kind=pd.Series(u).map(a.set_index('user').type).fillna('none').to_numpy(); start=pd.Series(u).map(a[a.type=='B1_role_change'].set_index('user').start_day).fillna(10**6).to_numpy(); r1=d>=start; keep=kind!=SLOW   # the main ranking measures leave out the slow-poisoning insiders (their earlier days are neither harmless nor labelled)
    m=dict(c=np.full(keep.sum(),c,'int32'),u=pd.factorize(u)[0][keep].astype('int32'),y=y[keep])
    for n in names:
        s=z[n]; k=pd.Series(s).groupby(d); top=k.rank(ascending=False,method='first').to_numpy()<=Q; m[n]=(k.rank(method='average')/k.transform('size')).to_numpy()[keep].astype('float32')
        f=pd.DataFrame(dict(user=u[y],type=kind[y],hit=top[y])).groupby(['user','type']).hit.mean().reset_index(name='share'); acc.append(f.assign(cohort=c,method=n)); q=pd.Series(top[r1]).groupby(u[r1]).sum(); role.append(pd.DataFrame(dict(user=q.index,reviews=q.to_numpy(),cohort=c,method=n)))
    main.append(pd.DataFrame(m))
acc=pd.concat(acc); role=pd.concat(role); main=pd.concat(main,ignore_index=True); acc.to_csv(O/'shares_by_insider.csv',index=False); role.to_csv(O/'reviews_role_change.csv',index=False)
P=acc.pivot(index=['cohort','user','type'],columns='method',values='share'); R=role.pivot(index=['cohort','user'],columns='method',values='reviews'); t=P.index.get_level_values('type'); M,L=P[t.isin(MAIN)],P[t==SLOW]; assert len(M)==320 and len(L)==80 and len(R)==80
rows=[dict(method=n,AP=AP(main.y,main[n]),AUC=AUC(main.y,main[n]),insiders=(M[n]>0).sum(),share=100*M[n].mean(),slow_insiders=(L[n]>0).sum(),slow_share=100*L[n].mean(),role_reviews=R[n].sum()) for n in names]; D=pd.DataFrame(rows); D.round(4).to_csv(O/'summary.csv',index=False); print(D.round(4).to_string(index=False))
def paired(a,b,B=100000):
    x=(a-b).to_numpy(float); m=x.mean(); hit=sum((np.abs((x*g.choice([-1,1],(B//10,len(x)))).mean(1))>=abs(m)-1e-12).sum() for _ in range(10)); bs=np.array([x[g.integers(0,len(x),len(x))].mean() for _ in range(10000)]); return m,*np.percentile(bs,[.5,99.5]),(hit+1)/(B+1)
print('\nPAIRED BY EMPLOYEE: difference, 99% interval, p'); G={}
def show(tag,a,b,k=100): G[tag]=v=paired(a*k,b*k); print(f'{tag}: {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}] p={v[3]:.5f}')
for b in ('EMA.1','EMA.02','SABM','Frozen'): show('main share New - '+b,M['Ref|New'],M['Ref|'+b])
for b in ('EMA.1','EMA.02','SABM','Frozen'): show('slow share New - '+b,L['Ref|New'],L['Ref|'+b])
for b in ('Frozen','EMA.1','SABM'): show('role reviews New - '+b,R['Ref|New'],R['Ref|'+b],1)
for b in ('Graph|P+R','Graph|P','Counts|P+R','Full|P','History|P+R+C','Graph|P+R+C'): show('main share RO1 - '+b,M['Full|P+R+C'],M[b])
# average precision: bootstrap of employees within cohort
C=['Graph|P+R','Graph|P','Counts|P+R','Full|P','History|P+R+C','Graph|P+R+C']; code=pd.factorize(main.c.to_numpy()*100000+main.u.to_numpy())[0]; first=pd.Series(main.c.to_numpy()).groupby(code).first().to_numpy(); groups=[np.flatnonzero(first==c) for c in range(8)]; pos=np.flatnonzero(main.y.to_numpy()); inv={}
for n in ['Full|P+R+C']+C: v,q=np.unique(-main[n].to_numpy(),return_inverse=True); inv[n]=(q.astype('int32'),len(v))
def wap(n,wc):
    q,k=inv[n]; tp=np.bincount(q[pos],wc[pos],k); al=np.bincount(q,wc,k).cumsum(); return (tp*tp.cumsum()/np.maximum(al,1e-9)).sum()/tp.sum()
one=np.ones(len(main)); assert abs(wap('Full|P+R+C',one)-D.set_index('method').AP['Full|P+R+C'])<1e-6; X=[]
for _ in range(1000):
    w=np.zeros(len(first)); [np.add.at(w,q[g.integers(0,len(q),len(q))],1) for q in groups]; wc=w[code]; X.append([wap(n,wc) for n in ['Full|P+R+C']+C])
X=np.array(X); print('\nAVERAGE PRECISION RO1 minus comparator: difference, 99% interval')
for i,n in enumerate(C,1): v=X[:,0]-X[:,i]; s=D.set_index('method').AP; G['AP '+n]=(s['Full|P+R+C']-s[n],*np.percentile(v,[.5,99.5])); print(f"{n}: {G['AP '+n][0]:+.4f} [{G['AP '+n][1]:+.4f}, {G['AP '+n][2]:+.4f}]")
a=D.set_index('method').AUC
ro1=all(G['AP '+n][1]>0 for n in ('Graph|P+R','Graph|P','Counts|P+R')) and all(a['Full|P+R+C']>=a[n] for n in ('Graph|P+R','Graph|P','Counts|P+R'))
win=lambda k:G[k][0]>0 and G[k][3]<.01
r2a=win('main share New - EMA.1') and win('main share New - EMA.02'); r2b=G['role reviews New - Frozen'][0]<0 and G['role reviews New - Frozen'][3]<.01 and G['main share New - Frozen'][1]>-2; r2c=win('slow share New - EMA.1') and win('slow share New - EMA.02')
print(f"\nRO1 {'PASSED' if ro1 else 'NOT PASSED'}\nRO2 detection against EMA {'PASSED' if r2a else 'NOT PASSED'}\nRO2 role changes against Frozen {'PASSED' if r2b else 'NOT PASSED'}\nRO2 slow poisoning against EMA {'PASSED' if r2c else 'NOT PASSED'}\nRO2 {'PASSED' if r2a and r2b and r2c else 'NOT PASSED'}")
B=P.groupby('type')[['Full|P+R+C','Graph|P+R','Graph|P','Ref|New','Ref|Frozen','Ref|EMA.1','Ref|SABM']].mean()*100; B.round(1).to_csv(O/'by_type.csv'); print(B.round(1).to_string())
