import pandas as pd,json,glob,sys; sys.path.insert(0,'/mnt/project-files/thesis/article_C/revision')
from evalc import boot_mean
G=pd.concat([pd.read_csv('/root/pc/planted.csv')]+[pd.read_csv(f) for f in glob.glob('/root/pc/desc?.csv')]); Z=pd.read_csv('/root/pc/athitd_set2.csv'); o={}
def f(k,q): w=q.pivot_table(index=['cohort','user'],columns='v',values='hit'); o[k]=dict(real=w.real.mean(),shuf=w.shuf.mean(),n=len(w),cohorts=w.index.get_level_values(0).nunique(),diff=[float(x) for x in boot_mean(w.real-w.shuf)])
for n,q in G.groupby('net'):
    f(n,q); [f(f'{n}{z:g}',r) for z,r in q.groupby('size')]
for n,q in Z.groupby('sig'): f('as' if '+' in n else 'asP',q)
json.dump(o,open('/root/pc/pc.json','w'),indent=1); print({k:(round(v['real'],1),round(v['shuf'],1),v['n'],[round(x,1) for x in v['diff']]) for k,v in o.items()})
