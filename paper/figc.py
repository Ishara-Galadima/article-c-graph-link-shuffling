import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({'font.family':'Liberation Serif','font.size':8,'pdf.fonttype':42}); B,O,G='#2a78d6','#d95926','#555555'
f=plt.figure(figsize=(3.45,2.5)); gs=f.add_gridspec(2,2,height_ratios=[1.25,1],hspace=.3,wspace=.12,left=.02,right=.98,top=.93,bottom=.165)
cnt=[3,8,5,2,6]; us=[0,0,1,2,3]; real=[0,1,1,2,2]; shuf=[2,1,0,2,1]
def g(ax,co,t,mark,Q):
    ax.set_xlim(-.55,1.5); ax.set_ylim(-.25,3.3); ax.axis('off'); ax.set_title(t,fontsize=8.5,fontweight='bold',loc='left',x=.0,pad=3); cy=[2.8,1.5,.2]
    for l,(u,c,k) in enumerate(zip(us,co,cnt)):
        y0=3-u; ax.plot([0,1],[y0,cy[c]],color=O if mark and co[l]!=real[l] else B,lw=.7+k*.22,zorder=1,solid_capstyle='round'); q=Q[l]; ax.text(q,y0+(cy[c]-y0)*q,str(k),fontsize=7.5,ha='center',va='center',bbox=dict(fc='white',ec='none',pad=.6),zorder=3)
    for u in range(4): ax.scatter(0,3-u,s=58,color='white',ec='#222',lw=.9,zorder=4); ax.text(-.14,3-u,f'u{u+1}',ha='right',va='center')
    for i,y in enumerate(cy): ax.scatter(1,y,s=58,marker='s',color='white',ec='#222',lw=.9,zorder=4); ax.text(1.14,y,f'c{i+1}',ha='left',va='center')
g(f.add_subplot(gs[0,0]),real,'(a) Real links',0,[.3,.34,.3,.3,.3]); g(f.add_subplot(gs[0,1]),shuf,'(b) Shuffled links',1,[.42,.2,.66,.2,.3])
a=f.add_subplot(gs[1,:]); a.axvspan(-5,5,color='#e8eef7',lw=0); a.axvline(0,color='#444',lw=1)
for y,(m,l,h,n,c) in enumerate([(-1,-7,5.6,'Undecided',G),(9,3,15,'Useful',O),(.5,-3,4,'Irrelevant',B)]): a.plot([l,h],[y,y],color=c,lw=2.2,solid_capstyle='butt'); a.scatter(m,y,s=30,color=c,ec='white',lw=.8,zorder=3); a.text(16.5,y,n,va='center',fontsize=8.5)
a.set_xlim(-9,24); a.set_ylim(-.6,2.6); a.set_yticks([]); a.set_xticks([-5,0,5],['−ε','0','+ε']); a.set_title('(c) Decision from the interval of δ (examples)',fontsize=8.5,fontweight='bold',loc='left',pad=3); [a.spines[s].set_visible(False) for s in('top','right','left')]; a.set_xlabel('Effect of the links, real minus shuffled',labelpad=1)
for e in('png','pdf'): f.savefig(f'fig/Fig1.{e}',dpi=400)
