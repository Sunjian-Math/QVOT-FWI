"""Plot saved elastic velocity fields; bilinear *display* only, profiles at physical nodes."""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import json, argparse
def plot(data, windows, out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42})
    keys=['Truth','Initial','NL2','GSOT','VUOT','QVOT']
    labels=['Reference','Initial',r'NL$_2$','GSOT','VUOT','QVOT']
    steps={'NL2':263,'GSOT':261,'VUOT':251,'QVOT':312}
    fields=[(r'$V_p$',(1850.,2400.)),(r'$V_s$',(990.,1400.))]
    def save(fig,name):
        fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
        fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.04)
        plt.close(fig)
    fig,ax=plt.subplots(2,6,figsize=(13.6,4.25),sharex=True,sharey=True,layout='constrained')
    for i,(field,lims) in enumerate(fields):
        for j,(key,label) in enumerate(zip(keys,labels)):
            a=ax[i,j];m=data[key][i]*1000
            assert np.min(m)>=lims[0] and np.max(m)<=lims[1]
            im=a.imshow(m,extent=(-2.5,392.5,292.5,-2.5),origin='upper',interpolation='bilinear',interpolation_stage='data',resample=True,cmap='jet',norm=Normalize(*lims),aspect='equal')
            a.set_xlim(0,390);a.set_ylim(290,0);a.set_xticks([0,100,200,300]);a.set_yticks([0,100,200]);a.tick_params(length=2.5,width=.6)
            if i==0:a.set_title(label+(f' ({steps[key]})' if key in steps else ''))
            if i==1:a.set_xlabel('Distance (m)')
            if j==0:a.set_ylabel('Depth (m)')
            for spine in a.spines.values():spine.set_linewidth(.6)
        cb=fig.colorbar(im,ax=list(ax[i]),fraction=.018,pad=.015,shrink=.95)
        cb.set_label(field+' (m/s)')
    save(fig,'Fig09_Circle_Models')
    colors={'Truth':'k','Initial':'0.6','NL2':'#1f77b4','GSOT':'#ff7f0e','VUOT':'#2ca02c','QVOT':'#b22222'}
    fig,ax=plt.subplots(2,2,figsize=(7.6,4.65),layout='constrained')
    for i,(field,_) in enumerate(fields):
        for j in range(2):
            a=ax[i,j];x=np.arange(79 if j==0 else 59)*5
            for key,label in zip(keys,labels):
                y=data[key][i,29,:] if j==0 else data[key][i,:,39]
                a.plot(x,1000*y,label=label,color=colors[key],lw=1.5 if key in ('Truth','QVOT') else .95,ls='--' if key=='Initial' else '-')
            a.set(xlabel='Distance (m)' if j==0 else 'Depth (m)',ylabel=field+' (m/s)',title=('Horizontal section' if j==0 else 'Vertical section') if i==0 else None)
            a.grid(alpha=.16,lw=.5)
    ax[0,0].legend(ncol=3,fontsize=7,loc='upper center',bbox_to_anchor=(1.03,1.35),frameon=False)
    save(fig,'Fig10_Circle_Central_Sections')
    fig,a=plt.subplots(figsize=(6.2,2.65),layout='constrained')
    for key,label in zip(keys[2:],labels[2:]):
        arr=np.asarray(windows[key]);a.plot(arr[:,0],arr[:,1],lw=1.2,label=label,color=colors[key]);a.scatter(*arr[-1],s=21,color=colors[key],zorder=3)
    a.axhline(1,color='k',ls='--',lw=.8);a.set(xlabel='Accepted updates',ylabel='Normalized stability ratio',yscale='log')
    a.legend(ncol=4,loc='upper right',frameon=False,fontsize=8);a.grid(alpha=.17,lw=.5)
    save(fig,'Fig16_Stopping_Evidence')
def from_archive(root):
    root=Path(root)
    obs=np.load(root/'observations.npz',allow_pickle=False)
    data={'Truth':obs['truth'],'Initial':obs['initial']}
    windows={}
    for m,s in [('NL2',263),('GSOT',261),('VUOT',251),('QVOT',312)]:
        data[m]=np.load(root/m/'models'/f'm_{s:03}.npy',allow_pickle=False)
        rows=json.loads((root/m/'windows.json').read_text());windows[m]=[[r['step'],r['ratio']] for r in rows]
    return data,windows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();plot(*from_archive(a.data),a.out)
