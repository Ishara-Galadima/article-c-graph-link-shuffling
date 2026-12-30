import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, json
plt.rcParams.update({'font.family':'Liberation Serif','font.size':8,'pdf.fonttype':42}); COL={'irrelevant':'#2a78d6','useful':'#d95926','undecided':'#555555'}; MK={'irrelevant':'o','useful':'s','undecided':'D'}
P=json.load(open('/root/pc/pc.json')); W=json.load(open('/mnt/project-files/thesis/article_C/wikipedia_test/results.json'))
def rule(l,h): return 'irrelevant' if l>-5 and h<5 else 'useful' if l>0 else 'undecided'
w=lambda k:(W[k]['d'],W[k]['lo'],W[k]['hi']); p=lambda k:tuple(P[k]['diff'])
A=[('Insiders, open data (set 2)',(.4,-2.8,4.0)),('Insiders, fixed test (set 3)',(-.3,-2.9,2.2)),('Insiders, second network',p('as')),('Wikipedia bans, TGN',w('tgn: real v shuffled auc')),('Wikipedia bans, attention only',w('att: real v shuffled auc')),('Wikipedia bans, memory only',w('mem: real v shuffled auc'))]
B=[('Planted groups, descriptors',p('desc')),('Planted groups, second network',p('athitd')),('Planted groups, main network',p('gnn')),('Wikipedia, next page, TGN',w('tgn: real v shuffled link'))]
lo=min(min(x[1][1] for x in A)-1,-8); hi=max(max(x[1][2] for x in A)+1,8)
f,(a,b)=plt.subplots(2,1,figsize=(3.45,2.75),height_ratios=[len(A),len(B)],gridspec_kw=dict(hspace=.62,left=.42,right=.98,top=.93,bottom=.13))
for ax,R,t in((a,A,'(a) Detection'),(b,B,'(b) Tasks in which the pairing must matter')):
    ax.axvspan(-5,5,color='#e8eef7',lw=0); ax.axvline(0,color='#444',lw=.8)
    for i,(n,(m,l,h)) in enumerate(R): r=rule(l,h); y=len(R)-1-i; ax.plot([l,h],[y,y],color=COL[r],lw=1.8,solid_capstyle='butt'); ax.scatter(m,y,s=24,marker=MK[r],color=COL[r],ec='white',lw=.6,zorder=3)
    ax.set_yticks(range(len(R)),[n for n,_ in R][::-1]); ax.tick_params(length=0,pad=2); ax.set_ylim(-.6,len(R)-.4); ax.set_title(t,fontsize=8.5,fontweight='bold',loc='left',x=-.7,pad=3); [ax.spines[s].set_visible(False) for s in('top','right','left')]
a.set_xlim(lo,hi); b.set_xlim(-6,102); b.set_xlabel('Effect of the links (points)',labelpad=1)
H=[plt.Line2D([],[],color=COL[k],marker=MK[k],ms=4,lw=1.6,label=k.capitalize()) for k in COL]; a.legend(handles=H,ncol=3,loc='upper center',bbox_to_anchor=(.1,-.12),frameon=False,fontsize=7.5,handlelength=1.5,columnspacing=1)
for e in('png','pdf'): f.savefig(f'fig/Fig2.{e}',dpi=400)
