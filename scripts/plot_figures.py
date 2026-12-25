"""Replot released aggregates or generate the original texture concept diagram."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def conceptual_diagram(output):
    fig, ax = plt.subplots(figsize=(10.4,4.9))
    fig.patch.set_facecolor('#f5f7fb')
    ax.set(xlim=(0,10.4), ylim=(0,4.9))
    ax.axis('off')
    ax.text(.5,4.43,'When pixel variation and feature diversity disagree',color='#172b42',fontsize=17,weight='bold')
    ax.text(.5,4.05,'Illustrative patterns drawn from shapes. Group counts come from the observed main cohort.',color='#43556a',fontsize=9.5)
    panels=[(.5,'High Laplacian / low ERank','18 images in opposing quartiles'),
            (5.42,'Low Laplacian / high ERank','16 images in opposing quartiles')]
    for x,title,label in panels:
        ax.add_patch(patches.FancyBboxPatch((x,1.12),4.47,2.58,boxstyle='round,pad=.07,rounding_size=.16',facecolor='white',edgecolor='#dce4ee'))
        ax.text(x+.19,3.30,title,color='#17334d',fontsize=11.2,weight='bold')
        ax.text(x+.19,1.31,label,color='#324c65',fontsize=9.4)
    for i in range(17):
        color='#274864' if i%2 else '#e4ebf3'
        ax.add_patch(patches.Rectangle((.72+i*.232,1.73),.233,1.35,color=color,lw=0))
    yy,xx=np.mgrid[-1:1:150j,-1:1:240j]
    pattern=np.exp(-((xx+.58)**2+(yy+.05)**2)/.17)*.54
    pattern+=np.exp(-((xx-.25)**2+(yy-.38)**2)/.22)*.48
    pattern+=np.exp(-((xx-.62)**2+(yy+.43)**2)/.13)*.62
    ax.imshow(pattern,extent=(5.65,9.65,1.73,3.08),origin='lower',vmin=0,vmax=1,cmap='GnBu',interpolation='bilinear',aspect='auto',zorder=2)
    ax.text(.52,.65,'Sharp, repeated edges can raise a pixel statistic.',fontsize=9.3,color='#43556a')
    ax.text(5.44,.65,'Soft contrast can coexist with diverse visual features.',fontsize=9.3,color='#43556a')
    fig.savefig(output,dpi=155,bbox_inches='tight',facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_performance(output):
    data = pd.read_csv(ROOT/'results/main-and-development-performance.csv')
    labels={'ERank-Mean':'Effective Rank','AttEntropy-Mean':'Attention entropy','Fixed-1':'Fixed-1',
            'Laplacian-Mean':'Laplacian default','Laplacian-Tuned-Joint':'Laplacian tuned'}
    fig,ax=plt.subplots(figsize=(8.5,4.4),layout='constrained')
    for method,label in labels.items():
        panel=data[(data.cohort=='main')&(data.method==method)].sort_values('k')
        ax.plot(panel.k,panel.mean_relative,marker='o',lw=1.7,label=label)
    ax.set(xlabel='Retained visual tokens',ylabel='Mean performance relative to Full (%)',xticks=[64,128])
    ax.grid(alpha=.23)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,loc='center left',bbox_to_anchor=(1,.5))
    fig.savefig(output,dpi=155,bbox_inches='tight',facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('figure',choices=['performance','concept'])
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    (plot_performance if args.figure=='performance' else conceptual_diagram)(args.output)
