import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description='Generate the protocol diagram used as Figure 1.')
parser.add_argument('--output',type=Path,default=Path('figures'))
args=parser.parse_args()
OUT=args.output; OUT.mkdir(parents=True,exist_ok=True)
navy='#234b68'; blue='#e4edf3'; pale='#f4f6f7'; red='#a64e40'; redfill='#f5e8e4'; green='#e7efeb'; ink='#26343d'; grey='#687680'; line='#aab4ba'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'ps.fonttype':42})
fig=plt.figure(figsize=(7.15,4.35)); ax=fig.add_axes([.025,.025,.95,.95]); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis('off')

def box(x,y,w,h,text,fc='white',ec=navy,lw=.85,fs=8.0,weight='normal',color=ink):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.025,rounding_size=.055',facecolor=fc,edgecolor=ec,linewidth=lw)
    ax.add_patch(p); ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,fontweight=weight,color=color,linespacing=1.0)

def arr(x1,y1,x2,y2,color=grey,lw=.9,ls='-'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8,linewidth=lw,color=color,linestyle=ls,shrinkA=1,shrinkB=1))

# Panel A
ax.text(.05,5.78,'A',fontsize=9.8,fontweight='bold',color=navy,va='center')
ax.text(.30,5.78,'Post-encoding feature zeroing',fontsize=9.5,fontweight='bold',color=ink,va='center')
ax.text(.30,5.49,'The complete token sequence is encoded; selected contextual outputs are then zeroed.',fontsize=8.0,color=grey,va='center')
# column labels
for x,t in [(.55,'Input tokens'),(3.55,'Encoder'),(5.08,'Retained text states'),(8.05,'Prediction')]:
    ax.text(x,5.12,t,fontsize=7.8,color=grey,fontweight='bold',ha='left',va='center')
# row A tokens
xs=[.55,1.03,1.69,2.22,2.72]; ws=[.38,.57,.46,.45,.54]
for t,x,w in zip(['I','really','like','this','movie'],xs,ws): box(x,4.53,w,.42,t,fc=redfill if t=='like' else blue,ec=red if t=='like' else navy,fs=8.0,weight='bold' if t=='like' else 'normal')
box(3.55,4.51,1.16,.46,'Frozen BERT',fc=pale,fs=8.0,weight='bold')
arr(3.24,4.74,3.53,4.74)
ox=[5.08,5.59,6.10,6.61,7.12]
for t,x in zip(['h₁','h₂','0','h₄','h₅'],ox): box(x,4.53,.40,.42,t,fc=redfill if t=='0' else green,ec=red if t=='0' else navy,fs=8.0,weight='bold')
arr(4.73,4.74,5.06,4.74)
box(8.05,4.51,1.47,.46,'Fixed predictor',fc=green,fs=8.0,weight='bold')
arr(7.55,4.74,8.03,4.74)
ax.text(6.31,4.27,'Unmasked states may retain contextual information from “like”',fontsize=7.8,color=red,ha='center',va='center')
ax.plot([5.77,7.32],[4.36,4.36],color=red,lw=.75,ls=(0,(2,2)))

# Panel B
ax.text(.05,3.72,'B',fontsize=9.8,fontweight='bold',color=navy,va='center')
ax.text(.30,3.72,'Pre-encoding UNK replacement',fontsize=9.5,fontweight='bold',color=ink,va='center')
ax.text(.30,3.43,'The original token is replaced before encoding; the same output position is then zeroed.',fontsize=8.0,color=grey,va='center')
for t,x,w in zip(['I','really','[UNK]','this','movie'],xs,ws): box(x,2.47,w,.42,t,fc=redfill if t=='[UNK]' else blue,ec=red if t=='[UNK]' else navy,fs=8.0,weight='bold' if t=='[UNK]' else 'normal')
box(3.55,2.45,1.16,.46,'Frozen BERT',fc=pale,fs=8.0,weight='bold')
arr(3.24,2.68,3.53,2.68)
for t,x in zip(['h₁′','h₂′','0','h₄′','h₅′'],ox): box(x,2.47,.40,.42,t,fc=redfill if t=='0' else green,ec=red if t=='0' else navy,fs=8.0,weight='bold')
arr(4.73,2.68,5.06,2.68)
box(8.05,2.45,1.47,.46,'Fixed predictor',fc=green,fs=8.0,weight='bold')
arr(7.55,2.68,8.03,2.68)
ax.text(1.94,2.23,'Original word is not supplied to the encoder',fontsize=7.8,color=red,ha='center',va='center')

# shared controls strip
box(.40,1.70,9.15,.34,'Shared controls: missing positions  •  attention and position masks  •  audio/visual features  •  downstream predictor',fc=pale,ec=line,lw=.65,fs=7.8)

# panel C matrix
ax.text(.05,1.30,'C',fontsize=9.8,fontweight='bold',color=navy,va='center')
ax.text(.30,1.30,'Crossed training and evaluation design',fontsize=9.5,fontweight='bold',color=ink,va='center')
ax.text(3.55,.99,'Evaluation stage',fontsize=7.8,fontweight='bold',color=grey,ha='center')
ax.text(2.80,.78,'Post',fontsize=7.8,fontweight='bold',color=ink,ha='center')
ax.text(3.78,.78,'Pre (UNK)',fontsize=7.8,fontweight='bold',color=ink,ha='center')
ax.text(.40,.43,'Training stage',fontsize=7.8,fontweight='bold',color=grey,ha='left',va='center')
ax.text(1.83,.61,'Post',fontsize=7.8,color=ink,ha='right',va='center')
ax.text(1.83,.25,'Pre (UNK)',fontsize=7.8,color=ink,ha='right',va='center')
for x,y,label,fc in [(2.32,.42,'Post → Post',blue),(3.30,.42,'Post → Pre',pale),(2.32,.06,'Pre → Post',pale),(3.30,.06,'Pre → Pre',blue)]: box(x,y,.92,.30,label,fc=fc,lw=.6,fs=7.2,weight='bold')
ax.text(4.65,.61,'Within each training stage, the same fitted weights are evaluated under both observation processes.',fontsize=7.8,color=ink,va='center')
ax.text(4.65,.25,'Primary contrasts are paired by clip, missing span and seed.',fontsize=8.0,color=grey,va='center')

fig.savefig(OUT/'Fig1.pdf',bbox_inches='tight',pad_inches=.035)
fig.savefig(OUT/'Fig1.svg',bbox_inches='tight',pad_inches=.035)
fig.savefig(OUT/'Fig1.eps',format='eps',bbox_inches='tight',pad_inches=.035)
fig.savefig(OUT/'Fig1.png',dpi=600,bbox_inches='tight',pad_inches=.035)
plt.close(fig)
