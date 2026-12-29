"""Set 3, run once after the score files are locked. python eval3.py SCORES SEALED OUTDIR"""
import sys,os; from evalc import *; import json
D,K,O=sys.argv[1:4]; os.makedirs(O,exist_ok=False); T,A=[pd.read_csv(K+'/'+f,dtype={'user':str}) for f in('SEALED_malicious_days.csv','SEALED_changed_accounts.csv')]
N=['Graph|P','Graph|P+A','Graph|P+A+V','Graph|P+A+own','Graph|A+V','Rewired|P+A+V','NoLearned|P+A+V','RewiredNet|P+A+V']; data,SH,RO=[],[],[]
for c in range(1,9):
    z=dict(np.load(f'{D}/r{c}.npz')); d,u,y,kind,rc=truth(z,c-1,T,A); m=kind!=MAINX; S=lambda n:sup(rk(d,z[n])); V=S('V'); P,a=S('Graph|P'),S('Graph|A')
    Q=dict(zip(N,(P,P+a,P+a+V,P+a+S('Personal z'),a+V,S('Graph rewired|P')+S('Graph rewired|A')+V,S('G no learned|P')+S('G no learned|A')+V,S('G rewired learned|P')+S('G rewired learned|A')+V)))
    data.append((y[m],pd.factorize(u[m])[0],{n:rk(d,Q[n])[m] for n in N}))
    f={n:top(d,u,Q[n]) for n in N}; k=y&m; SH.append(pd.DataFrame({n:100*pd.Series(f[n][k]).groupby(u[k]).mean() for n in N}).assign(cohort=c)); RO.append(pd.DataFrame({n:pd.Series(f[n][rc]).groupby(u[rc]).sum() for n in N}).assign(cohort=c))
SH=pd.concat(SH).set_index('cohort',append=True).swaplevel(); RO=pd.concat(RO).set_index('cohort',append=True).swaplevel(); est=np.array([[ap(y,s[n]) for n in N] for y,_,s in data]).mean(0); B=boot_ap(data,N); R=[]
def AP(a,b): i,j=N.index(a),N.index(b); return est[i]-est[j],*np.percentile(B[:,i]-B[:,j],[.5,99.5])
def rec(q,t,v,ok): R.append(dict(criterion=q,measure=t,estimate=v[0],low=v[1],high=v[2],met=bool(ok)))
v=AP('Graph|P+A+V','NoLearned|P+A+V'); rec('1 learned part adds','AP',v,v[1]>0)
v=boot_mean(SH['Graph|P+A+V']-SH['RewiredNet|P+A+V']); rec('2 network on real or shuffled links: equal within 5 points','share',v,v[1]>-5 and v[2]<5)
v=boot_mean(SH['Graph|P+A+V']-SH['Rewired|P+A+V']); rec('3 link information as a whole adds','share',v,v[1]>0)
v=AP('Graph|P+A','Graph|P'); rec('4 autoencoder adds','AP',v,v[1]>0)
v=AP('Graph|P+A+V','Graph|P+A'); rec('5 deviation adds','AP',v,v[1]>0)
v=boot_mean(SH['Graph|P+A+V']-SH['Graph|P+A+own']); rec('6 colleague correction changes less than 1 point','share',v,v[1]>-1 and v[2]<1)
v=boot_mean(RO['Graph|P+A+V']-RO['Graph|P+A']); rec('7 deviation saves role-change reviews','reviews per employee',v,v[2]<0)
v=boot_mean(SH['Graph|P+A+V']-SH['Graph|A+V']); rec('8 three confirmed incidents add','share',v,v[1]>0)
R=pd.DataFrame(R); R.to_csv(O+'/criteria.csv',index=False); print(R.round(4).to_string()); print(dict(zip(N,est.round(4)))); print(SH.mean().round(1).to_dict(),RO.mean().round(1).to_dict()); SH.to_csv(O+'/shares.csv'); RO.to_csv(O+'/role.csv')
