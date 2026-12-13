# Bar charts of the v4.4 benchmark results: mean over 5 seeds, error bar = SD, dots = single seeds.
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':8,'ytick.labelsize':8,
                     'legend.fontsize':8,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6})
short={'MLP (compound features only)':'MLP','GAT (plant as a node)':'GAT','Hypergraph (no GAT)':'Hyper','Hypergraph + GAT':'Hyper+GAT',
       'Popularity':'Popularity','Chem-kNN(k=20)':'kNN','Disease-kNN(SapBERT,k=20)':'kNN','Target-overlap z':'Target'}
order=['Popularity','kNN','Target','MLP','GAT','Hyper','Hyper+GAT']
col={'Popularity':'#4d4d4d','kNN':'#9a9a9a','Target':'#d0d0d0','MLP':'#0072B2','GAT':'#56B4E9','Hyper':'#E69F00','Hyper+GAT':'#D55E00'}
lab={'Popularity':'Popularity','kNN':'kNN (chemistry / disease name)','Target':'Target overlap','MLP':'MLP','GAT':'GAT (plant as node)','Hyper':'Hypergraph','Hyper+GAT':'Hypergraph + GAT'}
splits=[('random','Random split'),('plant','Plant split (unseen plants)'),('disease','Disease split (unseen diseases)')]
metrics=[('MRR','MRR',0.26),('Hits@10','Hits@10',0.62),('AUROC','AUROC',1.0)]
data={}
for sp,_ in splits:
    d=pd.read_csv(f'by_seed_{sp}.csv'); d['m']=d.model.map(short); data[sp]=d

fig,axes=plt.subplots(3,3,figsize=(7.2,5.6),sharey='row')
rng=np.random.RandomState(0)
for i,(k,yl,ymax) in enumerate(metrics):
    for j,(sp,title) in enumerate(splits):
        ax=axes[i,j]; d=data[sp]
        for x,m in enumerate(order):
            v=d[d.m==m].sort_values('seed')[k].values
            ax.bar(x,v.mean(),width=0.72,color=col[m],edgecolor='none',zorder=2)
            ax.errorbar(x,v.mean(),yerr=v.std(ddof=1),color='black',lw=0.7,capsize=1.8,capthick=0.7,zorder=3)
            ax.scatter(x+rng.uniform(-0.18,0.18,len(v)),v,s=5,color='white',edgecolor='black',lw=0.4,zorder=4)
        ax.set_xlim(-0.6,len(order)-0.4); ax.set_ylim(0,ymax)
        ax.set_xticks([])
        if k=='AUROC': ax.axhline(0.5,color='black',lw=0.5,ls=(0,(3,2)),zorder=1)
        if j==0: ax.set_ylabel(yl)
        else: ax.tick_params(labelleft=False)
        if i==0:
            ax.text(0.0,1.07,'abc'[j],transform=ax.transAxes,fontsize=10,fontweight='bold',ha='left',va='bottom')
            ax.text(0.075,1.07,title,transform=ax.transAxes,fontsize=8,ha='left',va='bottom')
hb=[Patch(facecolor=col[m],label=lab[m]) for m in order[:3]]
hl=[Patch(facecolor=col[m],label=lab[m]) for m in order[3:]]
l1=fig.legend(handles=hb,loc='upper left',ncol=3,frameon=False,bbox_to_anchor=(0.085,1.0),columnspacing=1.4,handlelength=1.1,handletextpad=0.5,title='Baselines',alignment='left')
l2=fig.legend(handles=hl,loc='upper left',ncol=4,frameon=False,bbox_to_anchor=(0.085,0.945),columnspacing=1.4,handlelength=1.1,handletextpad=0.5,title='Learned models',alignment='left')
for l in (l1,l2): l.get_title().set_fontsize(8); l.get_title().set_fontweight('bold')
fig.subplots_adjust(left=0.085,right=0.995,top=0.80,bottom=0.025,hspace=0.1,wspace=0.06)
fig.savefig('fig_results.png',dpi=400)
print('saved')
