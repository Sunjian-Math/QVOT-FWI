"""Publication figures from the frozen elastic circle checkpoints, no model changes."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import NullLocator, ScalarFormatter, LogLocator, LogFormatterMathtext
METHODS=['NL2','GSOT','VUOT','QVOT']
STOPS=dict(zip(METHODS,[263,261,251,312]))
KEYS=['Truth','Initial']+METHODS
LABELS=['True','Initial',r'NL$_2$','GSOT','VUOT','QVOT']
COLORS=dict(zip(KEYS,['#111111','#c53777','#0072bd','#00a676','#7f2dbf','#ed1c24']))
STYLE=dict(zip(KEYS,['-','--','-','--','-.',':']))
plt.rcParams.update({'font.family':'Liberation Serif','font.weight':'bold','font.size':10,
 'axes.labelweight':'bold','axes.titleweight':'bold','axes.titlesize':11,'axes.labelsize':10,
 'xtick.labelsize':9,'ytick.labelsize':9,'mathtext.fontset':'custom',
 'mathtext.rm':'Liberation Serif:bold','mathtext.it':'Liberation Serif:italic:bold',
 'mathtext.bf':'Liberation Serif:bold','pdf.fonttype':42,'axes.linewidth':.95,
 'xtick.major.width':.85,'ytick.major.width':.85,'xtick.major.size':3,'ytick.major.size':3,
 'xtick.direction':'in','ytick.direction':'in','legend.fontsize':9})
def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'),dpi=300,bbox_inches='tight',pad_inches=.045,metadata={'Author':''})
    fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.045)
    plt.close(fig)
def style(ax):
    ax.tick_params(top=True,right=True)
    ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
def load(root):
    z=np.load(root/'observations.npz',allow_pickle=False)
    data={'Truth':z['truth'],'Initial':z['initial']};windows={};scores={}
    for m,s in STOPS.items():
        data[m]=np.load(root/m/'models'/f'm_{s:03}.npy',allow_pickle=False)
        score=json.loads((root/m/'scores.json').read_text())
        scores[m]={r['step']:r for r in score}
        assert hashlib.sha256(np.ascontiguousarray(data[m]).tobytes()).hexdigest()==scores[m][s]['model_sha']
        windows[m]=json.loads((root/m/'windows.json').read_text())
        assert windows[m][-1]['step']==s and windows[m][-1]['consecutive']==20
        assert all(np.isfinite(scores[m][r['step']]['seconds']) for r in windows[m])
    return data,windows,scores
def plot(data,windows,scores,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Same serif typography, inward ticks, panel lettering and jet palette as original circle.
    fig=plt.figure(figsize=(7.35,7.24))
    grid=fig.add_gridspec(5,4,left=.095,right=.91,top=.95,bottom=.07,
        hspace=.34,wspace=.19,height_ratios=[1,1,.13,1,1],width_ratios=[1,1,1,.055])
    for field,(limits,ticks,fieldname,rows) in enumerate([
        ((1850,2400),[1850,2000,2200,2400],'P-wave velocity (m/s)',[0,1]),
        ((990,1400),[990,1100,1250,1400],'S-wave velocity (m/s)',[3,4])]):
        for j,(key,label) in enumerate(zip(KEYS,LABELS)):
            rr,col=divmod(j,3);a=fig.add_subplot(grid[rows[rr],col])
            m=1000*data[key][field]
            assert m.min()>=limits[0] and m.max()<=limits[1]
            im=a.imshow(m,extent=(-2.5,392.5,292.5,-2.5),origin='upper',
                interpolation='bilinear',interpolation_stage='data',resample=True,
                cmap='jet',norm=Normalize(*limits),aspect='equal')
            a.set(xlim=(0,390),ylim=(290,0),xticks=[0,150,300],yticks=[0,150,290])
            a.set_title(f'({chr(97+field*6+j)}) {label}',pad=3)
            a.tick_params(labelbottom=rr==1,labelleft=col==0)
            if rr==1:a.set_xlabel('Distance (m)',labelpad=2)
            if col==0:a.set_ylabel('Depth (m)',labelpad=2)
            style(a)
        cax=fig.add_subplot(grid[rows[0]:rows[-1]+1,3])
        cb=fig.colorbar(im,cax=cax,ticks=ticks)
        cb.set_label(fieldname,labelpad=4);cb.ax.tick_params(labelsize=8.5)
    save(fig,out,'Fig09_Circle_Models')
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.65))
    fig.subplots_adjust(left=.13,right=.97,bottom=.16,top=.94,wspace=.32,hspace=.40)
    for i in range(2):
        for j in range(2):
            a=axes[i,j];x=np.arange(79 if j==0 else 59)*5
            for key,label in zip(KEYS,LABELS):
                y=data[key][i,29,:] if j==0 else data[key][i,:,39]
                a.plot(x,1000*y,label=label,color=COLORS[key],lw=1.5 if key=='Truth' else 1.25,ls=STYLE[key])
            a.set(xlim=(0,390 if j==0 else 290),xticks=[0,100,200,300,390] if j==0 else [0,75,150,225,290],
                  xlabel='Distance (m)' if j==0 else 'Depth (m)',
                  ylabel=('P-wave' if i==0 else 'S-wave')+' velocity (m/s)')
            if i==0: a.set(ylim=(1825,2430),yticks=[1850,2000,2200,2400])
            else: a.set(ylim=(975,1410),yticks=[1000,1100,1250,1400])
            a.set_title(f'({chr(97+2*i+j)}) '+('z = 145 m' if j==0 else 'x = 195 m'),pad=3);style(a)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=6,loc='lower center',bbox_to_anchor=(.53,.04),
               frameon=False,columnspacing=1.2,handlelength=1.75,handletextpad=.35)
    save(fig,out,'Fig10_Circle_Central_Sections')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    plot(*load(a.data),a.out)
