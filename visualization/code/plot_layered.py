"""Replot the frozen R311 full-band velocities. Run from any working directory."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import ticker
s=Path(__file__).resolve().parent
z=np.load(s/'layered_velocity.npz',allow_pickle=False)
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':10.5,
                     'pdf.fonttype':42,'axes.linewidth':.65,'xtick.major.width':.6,
                     'ytick.major.width':.6,'xtick.major.size':2.4,'ytick.major.size':2.4})
f=plt.figure(figsize=(6.70,6.72),layout=None)
grid=f.add_gridspec(3,3,left=.105,right=.92,bottom=.105,top=.958,wspace=.22,hspace=.35,width_ratios=[1,1,.055])
x,z_m=z['x_m'],z['z_m']
extent=(x[0]-2.5,x[-1]+2.5,z_m[-1]+2.5,z_m[0]-2.5)
for i,(k,t) in enumerate([('truth','True model'),('initial','Initial model'),('nl2',r'NL$_2$'),('gsot','GSOT'),('vuot','VUOT'),('qvot','QVOT')]):
 r,c=divmod(i,2);ax=f.add_subplot(grid[r,c])
 im=ax.imshow(z[k],origin='upper',extent=extent,interpolation='nearest',norm=Normalize(2000,2700),cmap='jet',aspect='equal',rasterized=True)
 ax.set_xlim(0,390);ax.set_ylim(290,0);ax.set_xticks([0,100,200,300]);ax.set_yticks([0,100,200])
 ax.set_title(f'({chr(97+i)}) {t}',pad=4,fontsize=11.5)
 ax.tick_params(labelbottom=r==2,labelleft=c==0,labelsize=9,direction='out');ax.minorticks_off()
 if r==2:ax.set_xlabel('Horizontal distance (m)',labelpad=2)
 if c==0:ax.set_ylabel('Depth (m)',labelpad=2)
cax=f.add_axes([.917,.25,.020,.56]);cb=f.colorbar(im,cax=cax,ticks=[2000,2200,2400,2600,2700]);cb.ax.tick_params(labelsize=8.5);cb.set_label('Velocity (m/s)',labelpad=3)
out=s.parent/'figures'/'Fig07_Layered_velocity_fields.pdf'
f.savefig(out,dpi=300,bbox_inches='tight',pad_inches=.025,metadata={'Title':'Layered velocity reconstructions','Author':''})
