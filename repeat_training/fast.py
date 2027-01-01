"""Same network, computed only for the nodes that have a link in the window. Other nodes keep their state in the original code, so the result is the same."""
import torch; from torch.nn import functional as F
from src import fusionitd_wrg as W
ORIG=W.WRGTemporalAE.forward
def forward(s,g,prev):
    if not hasattr(g,'ix'):
        g.ix=torch.nonzero(g.active)[:,0]; m=torch.full((len(g.active),),-1,dtype=torch.long); m[g.ix]=torch.arange(len(g.ix))
        g.sub=W.Graph(g.x[g.ix],m[g.source],m[g.destination],g.attributes,g.weight,g.active[g.ix])
    q=g.sub; h=F.relu(s.input(q.x))
    for l in s.layers: h=s.dropout(l(h,q))
    a=s.gru(h,prev[g.ix]); return s.decoder(torch.cat([a[q.source],a[q.destination]],1)),prev.index_copy(0,g.ix,a)
W.WRGTemporalAE.forward=forward
