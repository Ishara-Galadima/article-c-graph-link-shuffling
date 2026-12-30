import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, json, numpy as np
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'Liberation Serif','font.size':8,'pdf.fonttype':42,'axes.linewidth':.6}); B,O,G,K='#2a78d6','#d95926','#8a8f98','#222'
def clean(a,k=('top','right')): [a.spines[s].set_visible(False) for s in k]; a.tick_params(length=2,width=.5,pad=2)
def save(f,n): [f.savefig(f'fig/{n}.{e}',dpi=400) for e in('png','pdf')]; plt.close(f)
def T(a,t): a.set_title(t,fontsize=8.5,fontweight='bold',loc='left',pad=4)
# 1: the question
f,(a,b)=plt.subplots(1,2,figsize=(3.45,1.55),gridspec_kw=dict(left=.095,right=.99,top=.86,bottom=.17,wspace=.12))
for x,t in((a,'(a) Usual reading'),(b,'(b) With the control')): clean(x); T(x,t); x.set_ylim(0,66); x.set_xlim(-.6,2.35); x.set_xticks([0,1],['No graph','Graph'])
b.set_yticks([]); b.spines['left'].set_visible(False); a.set_ylabel('Malicious days found (%)',labelpad=2,fontsize=7.5)
a.bar([0,1],[11.2,54.0],width=.55,color=[G,B]); a.text(0,12.5,'11.2',ha='center'); a.text(1,55.5,'54.0',ha='center'); a.annotate('',(1.42,54),(1.42,11.2),arrowprops=dict(arrowstyle='<->',lw=.8,color=K)); a.text(1.5,32,'+42.8\nlinks?',va='center',fontsize=8)
b.bar([0,1],[11.2,11.2],width=.55,color=G); b.bar(1,42.3,bottom=11.6,width=.55,color='#9db4cf'); b.bar(1,.9,bottom=54.2,width=.55,color=O); b.text(0,12.5,'11.2',ha='center'); b.text(1.36,33,'+42.3\nrecords,\nmemory',va='center',fontsize=8); b.text(1.36,56,'+0.4 links',va='center',fontsize=8); save(f,'Fig1')
# 2: the procedure
f=plt.figure(figsize=(3.45,2.75)); m=f.add_axes([0,0,1,1]); m.set_xlim(0,345); m.set_ylim(0,275); m.axis('off')
cnt=[3,8,5,2,6]; us=[0,0,1,2,3]; real=[0,1,1,2,2]; shuf=[2,1,0,2,1]
def g(x0,y0,co,mark,Q):
    U=[(x0,y0+66-22*i) for i in range(4)]; C=[(x0+62,y0+60-27*i) for i in range(3)]
    for l,(u,c,k) in enumerate(zip(us,co,cnt)):
        p,q=U[u],C[c]; m.plot([p[0],q[0]],[p[1],q[1]],color=O if mark and co[l]!=real[l] else B,lw=.6+k*.18,zorder=1); w=Q[l]; m.text(p[0]+(q[0]-p[0])*w,p[1]+(q[1]-p[1])*w,str(k),fontsize=6.8,ha='center',va='center',bbox=dict(fc='white',ec='none',pad=.4),zorder=3)
    for i,p in enumerate(U): m.scatter(*p,s=34,color='white',ec=K,lw=.8,zorder=4); m.text(p[0]-8,p[1],f'u{i+1}',ha='right',va='center',fontsize=7.5)
    for i,p in enumerate(C): m.scatter(*p,s=34,marker='s',color='white',ec=K,lw=.8,zorder=4); m.text(p[0]+8,p[1],f'c{i+1}',va='center',fontsize=7.5)
def box(x,y,w,h,t,c='#f3f5f8',e='#9aa3af',**k): m.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=4',fc=c,ec=e,lw=.7)); m.text(x+w/2,y+h/2,t,ha='center',va='center',**k)
def ar(p,q,c=K): m.annotate('',q,p,arrowprops=dict(arrowstyle='-|>',lw=.9,color=c,shrinkA=0,shrinkB=0,mutation_scale=8))
m.text(4,263,'(a) Real links',fontweight='bold',fontsize=8.5); m.text(4,161,'(b) Shuffled within the window',fontweight='bold',fontsize=8.5); g(24,184,real,0,[.3,.34,.3,.3,.3]); g(24,82,shuf,1,[.42,.2,.66,.2,.3])
ar((52,180),(52,173),O); m.text(58,175,'items exchanged, counts kept',fontsize=7.5,va='center',color='#444')
box(132,200,78,34,'Train $G$'); box(132,98,78,34,'Train $G$ again,\nsame settings'); ar((106,217),(130,217)); ar((106,115),(130,115))
box(238,200,98,34,'Quality $s(G)$'); box(238,98,98,34,'Quality $s(G^{\\pi})$'); ar((211,217),(236,217)); ar((211,115),(236,115)); box(238,150,98,32,'$\\delta=s(G)-s(G^{\\pi})$',c='#eaf1fb',e=B); ar((287,199),(287,184)); ar((287,133),(287,149))
m.text(4,66,'(c) Decision from the 99% interval of $\\delta$',fontweight='bold',fontsize=8.5); X=lambda v:92+v*6.5; m.axvspan(X(-5),X(5),ymin=8/275,ymax=58/275,color='#e4ecf7',lw=0); m.plot([X(0)]*2,[8,58],color='#444',lw=.7)
for y,(q,l,h,n,mk,d) in zip((49,33,17),[(.5,-3,4,'irrelevant','o','inside the margin'),(9,3,15,'useful','s','lower limit above zero'),(-1,-7,5.8,'undecided','D','anything else')]): m.plot([X(l),X(h)],[y,y],color=K,lw=1.5); m.scatter(X(q),y,s=18,marker=mk,color=K,ec='white',lw=.5,zorder=4); m.text(204,y,f'{n}: {d}',va='center',fontsize=8)
m.text(X(-5),2,'$-\\varepsilon$',ha='center',fontsize=7.5); m.text(X(5),2,'$+\\varepsilon$',ha='center',fontsize=7.5); save(f,'Fig2')
# 3: ablation
f,ax=plt.subplots(1,2,figsize=(3.45,1.65),gridspec_kw=dict(left=.385,right=.985,top=.87,bottom=.17,wspace=.1)); N=['Complete, real links','Links shuffled','Links, descriptors shuffled','No memory','No learned values','Daily counts only']
for x,v,t in((ax[0],[54.0,53.5,48.7,41.4,34.9,11.2],'Set 2 (open)'),(ax[1],[56.1,56.3,56.6,None,40.5,16.1],'Set 3 (fixed test)')):
    for i,q in enumerate(v):
        if q is None: x.text(1,5-i,'not run',va='center',fontsize=7.5,color='#555'); continue
        x.barh(5-i,q,height=.62,color=[B,O,O,G,G,G][i]); x.text(q+1.2,5-i,f'{q:.1f}',va='center',fontsize=7.5)
    x.set_yticks(range(6),N[::-1] if x is ax[0] else ['']*6); clean(x); x.tick_params(axis='y',length=0); x.set_xlim(0,72); x.set_xticks([0,25,50]); T(x,t)
f.text(.66,.015,'Malicious days found (%)',ha='center'); save(f,'Fig3')
# 4: what the networks read
H=json.load(open('margins.json')); P=json.load(open('/root/pc/pc.json')); f,(a,b)=plt.subplots(1,2,figsize=(3.45,1.6),gridspec_kw=dict(left=.03,right=.985,top=.86,bottom=.2,wspace=.22,width_ratios=[1.1,1])); e=np.array(H['edges']); c=(e[1:]+e[:-1])/2
for k,q,l in(('tgn_real',B,'Real'),('tgn_shuf',O,'Shuffled')): a.fill_between(c,H[k],color=q,alpha=.18,lw=0); a.plot(c,H[k],color=q,lw=1.4,label=l)
a.axvline(0,color='#444',lw=.7); a.set_yticks([]); clean(a,('top','right','left')); T(a,'(a) Wikipedia, TGN'); a.set_xlabel('Score: own page minus other',labelpad=1); a.legend(frameon=False,fontsize=7.5,loc='upper right',handlelength=1,borderpad=0,bbox_to_anchor=(1.04,1.02)); a.set_ylim(0); a.set_xlim(-8,20)
x=np.arange(3); r=[P[f'athitd{k}']['real'] for k in(2,4,8)]; s=[P[f'athitd{k}']['shuf'] for k in(2,4,8)]; b.bar(x-.2,r,.36,color=B); b.bar(x+.2,s,.36,color=O); [b.text(i-.2,v+2,f'{v:.0f}',ha='center',fontsize=7.5) for i,v in enumerate(r)]; [b.text(i+.2,v+2,f'{v:.0f}',ha='center',fontsize=7.5) for i,v in enumerate(s)]
b.set_xticks(x,['2','4','8']); clean(b,('top','right','left')); b.set_yticks([]); b.set_ylim(0,118); T(b,'(b) Planted, ATHITD'); b.set_xlabel('Group size; days found (%)',labelpad=1); save(f,'Fig4')
# 5: four insiders
D=json.load(open('traces.json')); f,ax=plt.subplots(2,2,figsize=(3.45,2.25),gridspec_kw=dict(left=.12,right=.985,top=.915,bottom=.225,wspace=.12,hspace=.52),sharey=True)
for x,(k,t) in zip(ax.flat,(('K1_leaver_removable','Removable storage'),('K2_colleague_machines',"Colleagues' computers"),('U1_cloud_upload','Cloud upload'),('U2_mail_forwarding','Forwarded email'))):
    q=D[k]; d=np.array(q['day']); bad=np.array(q['bad'])>0; lo,hi=d[bad].min()-6,d[bad].max()+6; w=(d>=lo)&(d<=hi); x.axhspan(.8,20,color='#e4ecf7',lw=0)
    for v,cc,mk in(('real',B,'o'),('shuf',O,'x')): y=np.array(q[v]); x.plot(d[w],y[w],color=cc,lw=.5,alpha=.55); x.scatter(d[w&bad],y[w&bad],s=9 if mk=='o' else 13,marker=mk,color=cc,lw=.8,zorder=3)
    x.set_yscale('log'); x.set_ylim(3000,.8); clean(x); x.set_yticks([1,20,500],['1','20','500']); x.minorticks_off(); T(x,t); x.title.set_fontsize(8); x.set_xticks([int(d[bad].min()),int(d[bad].max())])
f.text(.012,.57,'Daily rank',rotation=90,va='center'); f.text(.55,.105,'Day of the log',ha='center'); h=[plt.Line2D([],[],color=B,marker='o',ms=3,lw=.8,label='Real links'),plt.Line2D([],[],color=O,marker='x',ms=3.5,lw=.8,label='Shuffled links'),plt.Rectangle((0,0),1,1,color='#e4ecf7',label='Review list')]; f.legend(handles=h,ncol=3,frameon=False,loc='lower center',fontsize=7.5,handlelength=1.4,borderpad=0,bbox_to_anchor=(.55,.0)); save(f,'Fig5')
