"""Rearrange the original frozen figure panels, without changing any velocity pixels.
Run: python visualization/code/plot_square_noise.py
Shows clean and first seed at each noise level; the RMSE figure retains all seven runs.
"""
from pathlib import Path
import io
import fitz
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
source=root.parent/'source_panels'
out=root.parent/'figures'
docs=[fitz.open(source/f) for f in ('Fig11_SquareNoise_NL2_GSOT.pdf','Fig12_SquareNoise_VUOT_QVOT.pdf')]
# Original panel positions: clean row 1 col 3/4; 5% R1 row 2 col 1/2;
# 10% R1 row 3 col 3/4. We use identical indices for the two source PDFs.
selection=[(15,16),(17,18),(23,24)]
def get(d,xref):
    return np.array(Image.open(io.BytesIO(d.extract_image(xref)['image'])).convert('RGB'))
for d in docs:
    assert [x[0] for x in d[0].get_images()]==list(range(13,30))
assert np.array_equal(get(docs[0],29),get(docs[1],29))
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],
'font.size':10,'axes.labelweight':'bold','axes.linewidth':0.65,
'xtick.direction':'in','ytick.direction':'in','xtick.major.size':2.5,'ytick.major.size':2.5,
'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'stix'})
fig,axes=plt.subplots(3,4,figsize=(7.25,4.65))
fig.subplots_adjust(left=.152,right=.985,bottom=.225,top=.92,wspace=.09,hspace=.15)
methods=[r'NL$_2$','GSOT','VUOT','QVOT']
for r,xrefs in enumerate(selection):
    for c,ax in enumerate(axes[r]):
        rgb=get(docs[c//2],xrefs[c%2])
        assert rgb.shape==(309,414,3)
        ax.imshow(rgb,extent=(-2.5,392.5,292.5,-2.5),interpolation='none',aspect='equal')
        ax.set_xlim(-2.5,392.5);ax.set_ylim(292.5,-2.5)
        ax.set_xticks([0,150,300]);ax.set_yticks([0,150,290])
        ax.tick_params(top=True,right=True,labelsize=9,labelbottom=(r==2),labelleft=(c==0),pad=2)
        if r==0: ax.set_title(methods[c],weight='bold',pad=6,fontsize=12)
        
    pos=axes[r,0].get_position()
    fig.text(.012,(pos.y0+pos.y1)/2,['Clean','5%\n(R1)','10%\n(R1)'][r],va='center',ha='left',fontweight='bold',fontsize=10)
fig.text(.092,.57,'Depth (m)',rotation=90,va='center',ha='center',fontweight='bold',fontsize=10)
fig.text(.57,.163,'Distance (m)',ha='center',va='center',fontweight='bold',fontsize=10)
bar=fig.add_axes([.29,.092,.54,.026])
bar.imshow(get(docs[0],29),extent=(1800,2450,0,1),aspect='auto',interpolation='none')
bar.set_yticks([]);bar.set_xticks([1800,1950,2100,2250,2400,2450])
bar.tick_params(axis='x',labelsize=9,pad=2)
bar.set_xlabel('Velocity (m/s)',fontsize=10,labelpad=1,weight='bold')
fig.savefig(out/'Fig11_SquareNoise_Comparison.pdf',dpi=300)
fig.savefig(out/'Fig11_SquareNoise_Comparison.png',dpi=200)
