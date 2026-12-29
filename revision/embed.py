"""Train the graph network on days 0-149 without labels and save the 64 values. python embed.py SOURCE VARIANT OUT.npy
VARIANT: real | rewired | nostate (the recurrent state is set to zero before every day, in training and use) | seed7"""
from common import *
torch.set_num_threads(1); T=time.time(); src,v,out=sys.argv[1:4]; w,g,_,_=source(src); ep=80 if ':r52:' in src else 90
if v=='rewired': g=rewire(g)
if v=='seed7': _ms=torch.manual_seed; torch.manual_seed=lambda s:_ms(7)
if v=='nostate':
    from src import fusionitd_wrg as W; f=W.WRGTemporalAE.forward; W.WRGTemporalAE.forward=lambda s,q,p:f(s,q,torch.zeros_like(p))
E,_=wrg(w,g,None,ep); np.save(out,E); print(src,v,E.shape,round(time.time()-T),flush=True)
