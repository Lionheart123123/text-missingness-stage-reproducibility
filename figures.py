"""Generate manuscript Figures 2–5 from the numerical supplement."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from reproduce import MODELS
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=Path('figures'))
args=parser.parse_args()
args.output.mkdir(exist_ok=True,parents=True)
data=Path(__file__).resolve().parent/'summaries'
blue='#224c70'; red='#aa4525'; ink='#172b36'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'text.color':ink,'axes.labelcolor':ink})
def save(fig,name):
    fig.savefig(args.output/(name+'.pdf'),bbox_inches='tight',pad_inches=.05)
    fig.savefig(args.output/(name+'.eps'),format='eps',bbox_inches='tight',pad_inches=.05)
    fig.savefig(args.output/(name+'.png'),dpi=600,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
df=pd.read_csv(data/'metrics_mean_sd.csv')
fig,axes=plt.subplots(2,4,figsize=(9.25,4.25),sharey=True,layout='constrained')
for ax,(ds,m) in zip(axes.flat,MODELS):
    s=df[(df.dataset==ds)&(df.model==m)]
    ax.axvline(30,color='#bbb',lw=.8,zorder=0)
    for tr,ls in [('post','-'),('pre_unk','--')]:
        for ev,c,mk in [('post',blue,'o'),('pre_unk',red,'s')]:
            q=s[(s.train_kind==tr)&(s.eval_kind==ev)].sort_values('rate')
            ax.plot(q.rate*100,q.acc2_nonzero_mean*100,color=c,ls=ls,marker=mk,ms=3,lw=1.4)
    ax.set_title(ds+' · '+m.replace(' adapted','*'),fontsize=9)
    ax.set_xticks([10,30,50]);ax.grid(axis='y',alpha=.18);ax.tick_params(labelsize=8)
axes.flat[-1].axis('off')
axes.flat[-1].legend(handles=[Line2D([],[],color=c,ls=ls,marker=mk,label=tr+' / '+ev) for tr,ls in [('Post','-'),('Pre','--')] for ev,c,mk in [('Post',blue,'o'),('Pre',red,'s')]],loc='center',frameon=False,title='Training / evaluation',fontsize=8)
fig.supxlabel('Nominal text missingness (%)',fontsize=10);fig.supylabel('Acc-2 (%)',fontsize=10)
save(fig,'Fig2')
for name,file,metrics in [('Fig3','table2.csv',['acc2_gap_pp','mae_increase']),('Fig4','interaction.csv',['acc','mae'])]:
    fig,axes=plt.subplots(1,2,figsize=(8.0,3.25),sharey=True,layout='constrained')
    d=pd.read_csv(data/file)
    for j,(ax,met) in enumerate(zip(axes,metrics)):
        for idx,(ds,m) in enumerate(MODELS):
            sub=d[(d.dataset==ds)&(d.model==m)&(d.metric==met)]
            for _,r in sub.iterrows():
                tr=r.get('train_kind','interaction')
                y=6-idx+({'post':.13,'pre_unk':-.13}.get(tr,0))
                ax.errorbar(r['mean'],y,xerr=[[r['mean']-r.low],[r.high-r['mean']]],color=red if tr=='pre_unk' else blue,fmt='s' if tr=='pre_unk' else 'o',capsize=2,ms=4)
        ax.axvline(0,color='0.5',ls=':',lw=.9)
        ax.grid(axis='x',alpha=.18);ax.set_xlabel(['Acc-2 (percentage points)','MAE (intensity units)'][j])
    axes[0].set_yticks(np.arange(6,-1,-1),[ds+' / '+m.replace(' adapted','*') for ds,m in MODELS])
    if file=='table2.csv':
        axes[1].legend(handles=[Line2D([],[],color=c,marker=mk,ls='',label=l) for c,mk,l in [(blue,'o','Post-trained'),(red,'s','Pre-trained')]],loc='lower right',bbox_to_anchor=(1,1),ncol=2,fontsize=8,frameon=False)
    save(fig,name)
d=pd.read_csv(data/'diagnostic.csv').query('trained=="post" and stage=="post"')
fig,axes=plt.subplots(1,2,figsize=(7.4,2.55),layout='constrained',gridspec_kw={'width_ratios':[1.8,1]})
for ax,metrics,labels,unit in [(axes[0],['regression_flip','three_class_flip'],['Regression sign','Three-class decision'],'Interventions with a flip (%)'),(axes[1],['intensity_change'],['Intensity'],'Mean absolute change')]:
    for k,(sp,color) in enumerate([('keep',blue),('drop',red)]):
        f=d[d.specials==sp].set_index('metric').loc[metrics]
        x=np.arange(len(labels))+(k-.5)*.34
        ax.bar(x,f['mean'],width=.30,color=color,label='Keep CLS/SEP' if k==0 else 'Drop CLS/SEP')
        ax.errorbar(x,f['mean'],yerr=[f['mean']-f.low,f.high-f['mean']],fmt='none',ecolor=ink,capsize=3,lw=1)
    ax.set_xticks(np.arange(len(labels)),labels);ax.set_ylabel(unit);ax.grid(axis='y',alpha=.15)
axes[0].legend(loc='lower center',bbox_to_anchor=(.55,1),ncol=2,frameon=False,fontsize=8)
save(fig,'Fig5')

