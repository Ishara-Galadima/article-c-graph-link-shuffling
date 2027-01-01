"""Temporal graph network (Rossi et al. 2020; PyTorch Geometric implementation, its published example settings) on the public email log of a European research institution (SNAP email-Eu-core-temporal), trained WITHOUT labels on days 0 to 299.
python tgn.py NET LINKS SEED OUT.npz EPOCHS DATA.npz   NET: tgn (memory + attention) | att (attention, no memory) | mem (memory, no attention)   LINKS: real | shuf"""
import sys, time, numpy as np, torch
if not hasattr(torch.jit,'script'): torch.jit.script=lambda f=None,*a,**k:f     # this PyTorch version has no TorchScript; the library only uses it for speed
from torch.nn import Linear
from torch_geometric.nn import TGNMemory, TransformerConv
from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator, LastNeighborLoader
net,links,seed,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]; EP=int(sys.argv[5]) if len(sys.argv)>5 else 20
torch.set_num_threads(1); torch.manual_seed(seed); rng=np.random.default_rng(1000+seed); T0=time.time()
z=np.load(sys.argv[6]); u,i,t=z['u'],z['v'].copy(),z['t']; day=(t//86400).astype(int)      # the takeover labels are not read here
if links=='shuf':
    for d in np.unique(day): k=np.flatnonzero(day==d); i[k]=i[rng.permutation(k)]                            # senders keep mails and times; recipients keep their number of mails of the day
N=int(z['N']); nu=0; src=torch.from_numpy(u); dst=torch.from_numpy(i); tt=torch.from_numpy(t).long(); ntr=int((day<300).sum()); n=len(u); DIM=100; msg=torch.ones(n,1); ev0=int(sys.argv[7]) if len(sys.argv)>7 else 300; n1=int((day<ev0).sum())
class Att(torch.nn.Module):
    def __init__(s,te): super().__init__(); s.te=te; s.c=TransformerConv(DIM,DIM//2,heads=2,dropout=.1,edge_dim=msg.shape[1]+DIM)
    def forward(s,x,lu,ei,tn,m): return s.c(x,ei,torch.cat([m,s.te((lu[ei[1]]-tn).to(x.dtype))],-1)).relu()
class Link(torch.nn.Module):
    def __init__(s): super().__init__(); s.a=Linear(DIM,DIM); s.b=Linear(DIM,DIM); s.f=Linear(DIM,1); s.p=Linear(DIM,1)
    def forward(s,a,b): return s.f(s.a(a)*s.b(b)).view(-1)+s.p(b).view(-1)
mem=TGNMemory(N,msg.shape[1],DIM,DIM,message_module=IdentityMessage(msg.shape[1],DIM,DIM),aggregator_module=LastAggregator())
if net=='att': base=torch.nn.Embedding(2,DIM)                      # without memory a node starts from a learned vector of its type
ident=torch.nn.Embedding(N,DIM); torch.nn.init.normal_(ident.weight,std=.1); att=Att(mem.time_enc); lk=Link(); P=set(ident.parameters())|set(mem.parameters())|set(att.parameters())|set(lk.parameters())|(set(base.parameters()) if net=='att' else set())
opt=torch.optim.Adam(list(P),lr=1e-3); nb=LastNeighborLoader(N,size=10); assoc=torch.empty(N,dtype=torch.long); types=(torch.arange(N)>=nu).long(); last=torch.zeros(N,dtype=torch.long)
def embed(nodes,now):
    if net=='mem': q=nodes.unique(); assoc[q]=torch.arange(len(q)); return mem(q)[0]
    q,ei,e=nb(nodes.unique()); assoc[q]=torch.arange(len(q))
    if net=='tgn': x,lu=mem(q); x=x+ident(q)
    else: x=base(types[q]); lu=last[q]
    return att(x,lu,ei,tt[e],msg[e])+x
def step(b): 
    if net!='att': mem.update_state(src[b],dst[b],tt[b],msg[b])
    last[src[b]]=tt[b]; last[dst[b]]=tt[b]; nb.insert(src[b],dst[b])
def reset(): mem.reset_state(); nb.reset_state(); last.zero_()
bs=[slice(a,min(a+200,n)) for a in range(0,ntr,200)]; bs[-1]=slice(bs[-1].start,ntr); rest=[slice(a,min(a+200,n)) for a in range(ntr,n,200)]; bce=torch.nn.BCEWithLogitsLoss()
for ep in range(EP):
    mem.train(); att.train(); lk.train(); reset(); tot=0
    for b in bs:
        opt.zero_grad(); neg=torch.randint(nu,N,(b.stop-b.start,)); h=embed(torch.cat([src[b],dst[b],neg]),b); p=lk(h[assoc[src[b]]],h[assoc[dst[b]]]); q=lk(h[assoc[src[b]]],h[assoc[neg]])
        L=bce(p,torch.ones_like(p))+bce(q,torch.zeros_like(q)); step(b); L.backward(); torch.nn.utils.clip_grad_norm_(list(P),10.); opt.step(); mem.detach(); tot+=float(L.detach())
    print(net,links,seed,ep,round(tot/len(bs),4),round(time.time()-T0),flush=True)
# use: one pass over all edits; the state of a user is read BEFORE the current edit enters. Page of the edit against the page of another edit of the same day
nd=np.zeros(n,int)
for d in np.unique(day): k=np.flatnonzero(day==d); nd[k]=i[np.random.default_rng(77+d).permutation(k)]
nd=torch.from_numpy(nd); H=np.zeros((n,DIM),'float32'); sp=np.zeros(n,'float32'); sn=np.zeros(n,'float32'); mem.eval(); att.eval(); lk.eval(); reset()
with torch.no_grad():
    for b in bs+rest:
        h=embed(torch.cat([src[b],dst[b],nd[b]]),b); hs=h[assoc[src[b]]]; H[b]=hs.numpy(); sp[b]=lk(hs,h[assoc[dst[b]]]).numpy(); sn[b]=lk(hs,h[assoc[nd[b]]]).numpy(); step(b)
np.savez(out,sp=sp[ntr:],sn=sn[ntr:],same=(dst==nd).numpy()[ntr:]); print('saved',out,round(time.time()-T0),flush=True)
