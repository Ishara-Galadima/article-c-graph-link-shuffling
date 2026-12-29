"""Shared loading for the revision experiments of Article C. Reuses the archived pipeline without changing it."""
import sys,os; sys.path[:0]=['/mnt/project-files/thesis/ro12_test','/root/ph/ro3_confirm2','/root/ph/ro3_variation','/root/ph/ro3_stage1']; os.chdir('/root/ph/ro3_confirm2')
from pipeline import *
import method as M
ORIGIN=14611; S2='/mnt/project-files/thesis/ro2_published/run1/'
def simulated(edges,conf):
    """Activity file and confirmed incidents only; never the list of changed accounts."""
    g=pd.read_csv(edges,dtype={'user':str,'pc':str}); g['day']+=ORIGIN; w=windows(g); c=pd.read_csv(conf,dtype={'user':str}); assert c.day.between(150,174).all()
    y=pd.MultiIndex.from_frame(w[['user','day']]).isin(pd.MultiIndex.from_arrays([c.user,c.day+ORIGIN])).astype(int); assert y.sum()==len(c)
    return w,g,pd.read_csv(U+'PhD-Thesis/RO3_STAGE2_2026-12-24/inputs/profiles_r62.csv',dtype=str).fillna('UNKNOWN'),y
def source(a):
    """'cert:r42:1' or 'sim:DIR:3'"""
    k,p,s=a.split(':'); return cert(p,int(s)) if k=='cert' else simulated(f'{p}/cohort{s}_edges.csv.gz',f'{p}/cohort{s}_confirmed_incidents.csv')
def rewire(g,seed=2026):
    """Shuffle the computers among the links of the same day and period. Every employee keeps the number of links and their counts;
    every computer keeps its number of links; who is linked to which computer becomes random."""
    g=g.reset_index(drop=True).copy(); r=np.random.default_rng(seed); pc=g.pc.to_numpy(object).copy()
    for ix in g.groupby(['day','work']).indices.values(): pc[ix]=pc[r.permutation(ix)]
    g['pc']=pc; return g
