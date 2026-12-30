"""Redraw the exact frozen paper data only. No inversion, optimization, refitting,
interpolation of missing observations, or clipping of velocity arrays.
Historical Matplotlib source for the 2026-12-26 layout revision. For the current consolidated square-noise paper figure, use plot_square_noise.py; the historical two-panel renderer is retained for reproducibility."""
from pathlib import Path
import argparse,csv,json,hashlib,re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm
from matplotlib.ticker import FixedLocator,NullLocator,NullFormatter,MaxNLocator,ScalarFormatter,LogFormatterMathtext
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import uniform_filter
from scipy.interpolate import RegularGridInterpolator
import fitz
from PIL import Image

M=("NL2","GSOT","VUOT","QVOT")
C=dict(zip(M,("#0072B2","#009E73","#7B3AB7","#D62728")))
LS=dict(zip(M,("-","--","-.",":")))
MK=dict(zip(M,("o","s","^","D")))
LAB={"NL2":"NL₂","GSOT":"GSOT","VUOT":"VUOT","QVOT":"QVOT"}
BLACK="#111111"; ROSE="#B04475"; NAVY="#163A73"; WHITE="#ffffff"
W=170.; DPI=300
P=Path(__file__).resolve().parents[1]
OUT=P/"figures"
SOURCES={}; FIGS=[]; MODELS={}
def activate():
 from matplotlib import font_manager
 avail={f.name for f in font_manager.fontManager.ttflist}
 font=next((f for f in ("Times New Roman","Liberation Serif") if f in avail),None)
 if font is None:raise ValueError("Install Times New Roman or Liberation Serif")
 plt.rcParams.update({"font.family":font,"font.size":9.5,"font.weight":"bold","axes.labelweight":"bold","axes.titlesize":9.5,"axes.titleweight":"bold","axes.labelsize":9.5,"legend.fontsize":8.6,"xtick.labelsize":8.4,"ytick.labelsize":8.4,"axes.linewidth":1.0,"axes.edgecolor":BLACK,"xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,"xtick.minor.visible":False,"ytick.minor.visible":False,"xtick.major.width":.9,"ytick.major.width":.9,"xtick.major.size":3.,"ytick.major.size":3.,"axes.grid":False,"pdf.fonttype":42,"mathtext.fontset":"stix","axes.unicode_minus":False,"savefig.facecolor":WHITE,"figure.facecolor":WHITE})
 return font
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,role):
 SOURCES[role]={"file":p.name,"sha256":sha(p)}
 return p
def csvread(p,role):
 return list(csv.DictReader(read(p,role).open(encoding="utf-8-sig")))
def f(rows,k):return np.array([float(r[k]) for r in rows])
def pd(p,role):
 with np.load(read(p,role),allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
def fmt(ax):
 ax.minorticks_off();ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
 ax.xaxis.set_minor_formatter(NullFormatter());ax.yaxis.set_minor_formatter(NullFormatter())
 ax.tick_params(axis="both",which="major",direction="in",top=True,right=True,length=3,pad=2,width=.9)
 ax.tick_params(axis="both",which="minor",length=0,bottom=False,top=False,left=False,right=False)
 for s in ax.spines.values():s.set_linewidth(1.)
def label(ax,i,t):ax.set_title(f"({chr(97+i)}) {t}",pad=4,loc="center")
def ntick(ax,n=4):ax.xaxis.set_major_locator(MaxNLocator(nbins=n-1));ax.yaxis.set_major_locator(MaxNLocator(nbins=n-1));fmt(ax)
def fixed(ax,x=None,y=None):
 if x is not None:ax.xaxis.set_major_locator(FixedLocator(x))
 if y is not None:ax.yaxis.set_major_locator(FixedLocator(y))
 fmt(ax)
def square_grid(nr,nc,*,top=10,bottom=21,left=14,right=6,gap=16,vgap=18,ratio=1):
 aw=(W-left-right-(nc-1)*gap)/nc; ah=aw*ratio
 H=top+nr*ah+(nr-1)*vgap+bottom
 fig=plt.figure(figsize=(W/25.4,H/25.4))
 A=[]
 for i in range(nr):
  for j in range(nc):
   x=left+j*(aw+gap);y=top+i*(ah+vgap)
   A.append(fig.add_axes([x/W,1-(y+ah)/H,aw/W,ah/H]))
 return fig,A,H,aw,ah
def shared_legend(fig,H,handles,ncol=4,mm=4,fs=8.5):
 return fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,mm/H),ncol=ncol,frameon=False,columnspacing=1.05,handlelength=1.5,handletextpad=.4,borderaxespad=0.,fontsize=fs)
def method_handles(mark=False):
 return [Line2D([],[],color=C[m],ls=LS[m],marker=MK[m] if mark else None,ms=4,label=LAB[m],lw=1.45) for m in M]
def lh(c,l,ls="-",mk=None):return Line2D([],[],color=c,label=l,ls=ls,marker=mk,lw=1.45,ms=4)
def series(ax,m,x,y,marker=False):ax.plot(x,y,color=C[m],ls=LS[m],lw=1.4,marker=MK[m] if marker else None,ms=3.6,markerfacecolor=WHITE if marker else None,markeredgewidth=.9,label=LAB[m])
def zero(ax,x=False,y=True):
 if x:ax.axvline(0,color=BLACK,ls=":",lw=.7,zorder=0)
 if y:ax.axhline(0,color=BLACK,ls=":",lw=.7,zorder=0)
def save(fig,n,stem,title):
 fig.canvas.draw()
 # Verify no minor tick artists visible anywhere, incl. colorbar.
 ax_meta=[]
 for a in fig.axes:
  fmt(a)
  ax_meta.append({"bounds":list(a.get_position().bounds),"xticks":a.get_xticks().tolist(),"yticks":a.get_yticks().tolist(),"minor_x":len(a.get_xticks(minor=True)),"minor_y":len(a.get_yticks(minor=True))})
  assert not len(a.get_xticks(minor=True)) and not len(a.get_yticks(minor=True))
 dest=f"Figure_{n:02d}_{stem}"
 for ext in ("pdf","png"):fig.savefig(OUT/f"{dest}.{ext}",dpi=DPI,bbox_inches=None)
 plt.close(fig)
 pdf=OUT/f"{dest}.pdf";png=OUT/f"{dest}.png";p=fitz.open(pdf);pg=p[0]
 assert len(p)==1 and abs(pg.rect.width*25.4/72-W)<.04
 fonts=set(x[3].split("+")[-1] for x in pg.get_fonts())
 assert any("LiberationSerif" in v or "TimesNewRoman" in v for v in fonts)
 blocks=[b for b in pg.get_text("blocks") if b[4].strip() and b[6]==0]
 margin=min(min(b[0],b[1],pg.rect.width-b[2],pg.rect.height-b[3]) for b in blocks)
 assert margin>=0,(n,stem,margin)
 im=Image.open(png);im.load();assert all(abs(v-DPI)<.05 for v in im.info["dpi"])
 FIGS.append(dict(figure_number=n,source_package="delta",original_relative_stem=dest,final_figure_stem=dest,pdf_SHA256=sha(pdf),png_SHA256=sha(png),width_mm=pg.rect.width*25.4/72,png_dpi=im.info["dpi"][0],embedded_font_families=";".join(sorted(fonts)),min_visible_text_margin_pt=margin,title=title,axes_meta=ax_meta))
 print(f"PASS Figure {n:02}: {stem}, {W} mm, text margin {margin:.2f} pt, {im.size}, no minor ticks",flush=True)

def make_wave(wr):
 r=wr/"results";rr=csvread(r/"scan.csv","wave_scan")
 gr=csvread(r/"qvot_geometry.csv","wave_geometry")
 sh=csvread(r/"sharp_certificate.csv","wave_sharp_cert")
 a=pd(r/"relative_multievent/waveforms.npz","wave_multievent_arrays")
 x0=int(np.flatnonzero(np.isclose(a["shift_cycles"],.75))[0])
 t=a["time_s"]*1000; d=a["target"][0,1]; y=a["prediction"][x0][0,1]
 fig,A,H,_,_=square_grid(1,3,top=11,bottom=26,left=14,right=5,gap=14)
 ax=A[0];ax.plot(t,d,color=BLACK,lw=1.35,label="Observed");ax.plot(t,y,color=ROSE,lw=1.3,ls="--",label="Predicted")
 ax.set(xlabel="Time (ms)",ylabel="Amplitude",xlim=(t[0],t[-1]));ntick(ax);label(ax,0,"Waveforms")
 ax.legend(loc="upper right",frameon=False,fontsize=7.4,handlelength=1.15,labelspacing=.15)
 for i,(k,yl,ti) in enumerate([("J_display",r"$J(\tau)/J(0.5T)$","Mismatch"),("dJ_display_dx",r"$TJ'(\tau)/J(0.5T)$","Directional derivative")],1):
  ax=A[i]
  for m in M:
   s=sorted((v for v in rr if v["scenario"]=="relative_multievent" and v["method"]==m),key=lambda v:float(v["x_cycles"]))
   assert len(s)==81
   series(ax,m,f(s,"x_cycles"),f(s,k))
  ax.set(xlim=(-2,2),xlabel=r"Shift $\tau/T$",ylabel=yl);fixed(ax,x=(-2,-1,0,1,2));ax.yaxis.set_major_locator(MaxNLocator(4));label(ax,i,ti)
  zero(ax,x=True,y=i==2)
 shared_legend(fig,H,method_handles(),mm=3,ncol=4)
 save(fig,1,"Fig_Mechanism_Multievent","Data-domain shift sensitivity")
 fig,A,H,_,_=square_grid(1,3,top=11,bottom=34,left=14,right=5,gap=14)
 g=sorted([q for q in gr if q["scenario"]=="relative_multievent"],key=lambda q:float(q["x_cycles"]));s=sorted([q for q in sh if q["scenario"]=="relative_multievent"],key=lambda q:float(q["x_cycles"]))
 x=f(g,"x_cycles");ref=f(g,"raw_reference_J");assert len(g)==len(s)==81 and np.array_equal(x,f(s,"x_cycles"))
 for i,cols,yl,ti in [(0,("J_env","J_pol","exact_J"),r"$J/J(0.5T)$","Energy decomposition"),(1,("dJ_env_dx","dJ_pol_dx","exact_deriv"),r"$TJ'/J(0.5T)$","Derivative decomposition")]:
  ax=A[i]
  for k,co,ls in zip(cols,(C["NL2"],C["VUOT"],C["QVOT"]),("-","--","-.")):ax.plot(x,f(g,k)/ref,color=co,ls=ls,lw=1.35)
  ax.set(xlabel=r"Shift $\tau/T$",ylabel=yl,xlim=(-2,2));fixed(ax,x=(-2,-1,0,1,2));ax.yaxis.set_major_locator(MaxNLocator(4));zero(ax,x=True,y=True);label(ax,i,ti)
 ax=A[2]
 ax.plot(x,np.sign(x)*f(g,"exact_deriv")/ref,color=C["QVOT"],ls="-.",lw=1.35)
 ax.plot(x,f(g,"certificate_margin_signed")/ref,color=C["GSOT"],ls="--",lw=1.35)
 ax.plot(x,f(s,"sharp_certificate_margin")/ref,color=C["VUOT"],ls="-.",lw=1.35)
 passed=np.array([q["sharp_sufficient_certificate"]=="True" for q in s]);assert passed.sum()==14
 ax.scatter(x[passed],np.zeros(passed.sum()),s=15,color=C["VUOT"],marker="o",facecolors=WHITE,edgecolors=C["VUOT"],linewidths=.8,zorder=5)
 ax.set(xlabel=r"Shift $\tau/T$",ylabel="Signed normalized slope",xlim=(-2,2));fixed(ax,x=(-2,-1,0,1,2));ax.yaxis.set_major_locator(MaxNLocator(4));zero(ax,x=True,y=True);label(ax,2,"Direction certificate")
 shared_legend(fig,H,[lh(C["NL2"],"Common"),lh(C["VUOT"],"Polarization","--"),lh(C["QVOT"],"Total / actual","-."),lh(C["GSOT"],"Coarse bound","--"),lh(C["VUOT"],"Sharp bound","-."),Line2D([],[],color=C["VUOT"],ls="None",marker="o",markerfacecolor=WHITE,markeredgecolor=C["VUOT"],markeredgewidth=.8,ms=4,label="Certified sample")],ncol=3,mm=2,fs=8.2)
 save(fig,2,"Fig_Mechanism_QVOT_CommonPolarization","Common-mode and polarization mechanism")

def make_graph(root):
 r=root/"results";rr=csvread(r/"graph_direction_sweep.csv","graph_direction_sweep")
 fig,A,H,_,_=square_grid(2,2,top=11,bottom=23,left=15,right=8,gap=19,vgap=19)
 for i,(name,title) in enumerate(zip(("source","receiver","time","cross_sign"),("Source coupling","Receiver coupling","Time coupling","Cross-sign coupling"))):
  ax=A[i]
  for m in M:
   vals=sorted((v for v in rr if v["prediction_archive"]==m and v["edge_family"]==name),key=lambda v:float(v["weight_multiplier"]),reverse=True);assert len(vals)==7
   series(ax,m,f(vals,"weight_multiplier"),f(vals,"lambda_J_over_beta"),True)
  ax.set(xscale="log",yscale="log",xlim=(1,1e-6),ylim=(.83,1e3),xlabel=r"Edge multiplier $\lambda$",ylabel=r"$\lambda J_\lambda/\beta$")
  fixed(ax,x=(1,1e-2,1e-4,1e-6),y=(1,10,100,1000));ax.axhline(1,color=BLACK,lw=.8,ls=":");label(ax,i,title)
 handles=method_handles(True)
 for h in handles:h.set_markerfacecolor(WHITE);h.set_markeredgewidth(.9)
 shared_legend(fig,H,handles,mm=3).set_title("Prediction source",prop={"size":8.5,"weight":"bold"})
 save(fig,3,"Graph_Coarse_Limit","Directional graph-weakening asymptote")
 d=json.loads(read(r/"controlled_gain_audit.json","gain_audit").read_text())["nonuniform_shot_gain"]
 a=pd(root/"data/circle_R231_native300_waveforms.npz","graph_archived_waveforms");x=a["source_depth_m"]
 g=[v for v in csvread(r/"controlled_gain_sweep.csv","gain_sweep") if v["condition"]=="nonuniform_shot_gain"]
 gx=[v for v in csvread(r/"controlled_gain_gradient_components.csv","gain_gradients") if v["condition"]=="nonuniform_shot_gain"]
 fig,A,H,_,_=square_grid(2,2,top=11,bottom=15,left=15,right=8,gap=19,vgap=19)
 a0,b,c,e=A
 a0.plot(x,d["gain"],color=C["NL2"],marker="o",lw=1.35,ms=4,label="Relative gain")
 a0.axhline(float(np.exp(.2)),color=BLACK,ls="--",lw=.85,label="Common gain")
 a0.set(xlabel="Shot depth (m)",ylabel="Positive gain",ylim=(.78,1.27));fixed(a0,x=x,y=(.8,1.,1.2));label(a0,0,"Applied gains")
 a0.legend(loc="lower right",frameon=False,handlelength=1.15,fontsize=8.2)
 # This is the exact original signed imbalance vector: a point-line, not bars.
 q=100*np.asarray(d["component_imbalance"])
 b.plot(x,q,color=C["QVOT"],lw=1.55,marker="D",ms=4,markerfacecolor=WHITE,markeredgewidth=1.1)
 b.axhline(0,color=BLACK,ls=":",lw=.85)
 b.set(xlabel="Shot depth (m)",ylabel="Mass imbalance (%)",ylim=(-2.5,2.5));fixed(b,x=x,y=(-2,-1,0,1,2));label(b,1,"Lifted mass imbalance")
 lam=f(g,"lambda_source")
 c.loglog(lam,f(g,"relative_value_limit_error"),color=C["NL2"],marker="o",markerfacecolor=WHITE,markeredgewidth=.9,lw=1.35,ms=5.8,label="Value")
 c.loglog(lam,f(g,"relative_gradient_limit_error"),color=C["QVOT"],marker="x",markeredgewidth=1.,ls="--",lw=1.35,ms=4.2,label="Gradient")
 c.set(xlim=(1,1e-6),xlabel=r"Shot multiplier $\lambda$",ylabel="Relative limit error");fixed(c,x=(1,1e-2,1e-4,1e-6));c.yaxis.set_major_locator(MaxNLocator(4) if c.get_yscale()!="log" else FixedLocator((1,.01,1e-4,1e-6)));c.set_ylim(1e-6,1.3);label(c,2,"Coarse-limit error");c.legend(loc="upper right",frameon=False,fontsize=8.2,handlelength=1.15)
 e.plot(x,d["beta_gradient"],color=BLACK,lw=1.45,label=r"Coarse $\nabla_\alpha\beta$")
 for l,co,m in [(1e-2,C["GSOT"],"s"),(1e-6,C["QVOT"],"o")]:
  y=[float(v["lambda_gradient_log_gain"]) for v in gx if float(v["lambda_source"])==l];assert len(y)==5
  e.plot(x,y,marker=m,ls="None",ms=5,markerfacecolor=WHITE,color=co,markeredgewidth=1.1,label=("$\\lambda=10^{-2}$" if l==.01 else "$\\lambda=10^{-6}$"))
 e.axhline(0,color=BLACK,lw=.7,ls=":");e.set(xlabel="Shot depth (m)",ylabel=r"$\lambda\nabla_\alpha J_\lambda$",ylim=(-.15,.15));fixed(e,x=x,y=(-.1,0,.1));label(e,3,"Gain derivatives");e.legend(loc="upper left",frameon=False,fontsize=8.2,handlelength=1.2)
 save(fig,4,"Controlled_Shot_Gain","Relative shot-gain and common-gain control")
 q=pd(r/"potential_adjoint_native_and_weakening.npz","graph_potential_adjoint")
 # Figure 5: discrete source-position wiggle traces. The vertical displacement is
 # a plotted amplitude scale only; every trace retains all original time samples.
 d=a["observation"];y=a["prediction_QVOT"];rec=d.shape[1]//2;t=a["time_s"]*1000;z=a["source_depth_m"]
 assert d.shape==y.shape==(5,14,66)
 assert np.array_equal(z,np.array([40,90,140,190,240]))
 assert np.isclose(a["receiver_depth_m"][rec],160.)
 assert np.all(np.isfinite(t)) and np.allclose(np.diff(t),4.5)
 pairs=[(d/np.linalg.norm(d),y/np.linalg.norm(y)),(.5*(q["phi_plus_native"]+q["phi_minus_native"]),.5*(q["phi_plus_source_weak001"]+q["phi_minus_source_weak001"])),(q["adjoint_native"],q["adjoint_source_weak001"])]
 titles=[("Observed waveform","Fixed prediction"),("Native potential","Weakened potential"),("Native data adjoint","Weakened data adjoint")]
 NEG="#2166AC"; POS="#B2182B"; BASE="#969696"
 fig,A,H,aw,ah=square_grid(2,3,top=10,bottom=32,left=14,right=5,gap=8,vgap=12)
 fig.set_dpi(300)
 for j,pair in enumerate(pairs):
     lim=max(float(np.abs(v).max()) for v in pair);assert lim>0
     for i,v in enumerate(pair):
         ax=A[i*3+j]
         for depth,trace in zip(z,v[:,rec,:]):
             disp=depth+22*trace/lim
             ax.plot(t,np.full_like(t,depth),color=BASE,ls=":",lw=.45,zorder=0)
             ax.fill_between(t,depth,disp,where=trace<=0,interpolate=True,color=NEG,alpha=.76,lw=0,zorder=2.5,antialiased=True,snap=None,edgecolor="none")
             ax.fill_between(t,depth,disp,where=trace>=0,interpolate=True,color=POS,alpha=.76,lw=0,zorder=2.5,antialiased=True,snap=None,edgecolor="none")
             ax.plot(t,disp,color="#151515",lw=.8,zorder=3)
         ax.set(xlim=(t[0]-(t[1]-t[0])/2,t[-1]+(t[1]-t[0])/2),ylim=(z[-1]+25,z[0]-25))
         fixed(ax,x=(0,100,200),y=z);label(ax,i*3+j,titles[j][i])
         ax.tick_params(labelbottom=i==1,labelleft=j==0,labelsize=8)
         if i==1:ax.set_xlabel("Time (ms)")
         if j==0:ax.set_ylabel("Shot depth (m)")
     px=A[3+j].get_position()
     ex=int(np.floor(np.log10(lim)));value=lim/(10.**ex)
     fig.text(px.x0+px.width/2,14.25/H,rf"Full scale: $\pm{value:.2f}\times10^{{{ex}}}$",ha="center",va="center",fontsize=8.1)
 fig.legend(handles=[Patch(facecolor=NEG,alpha=.76,label="Negative"),Patch(facecolor=POS,alpha=.76,label="Positive"),Line2D([],[],color=BASE,ls=":",lw=.6,label="Shot baseline")],loc="lower center",bbox_to_anchor=(.5,8.32/H),ncol=3,frameon=False,columnspacing=1.2,handlelength=1.3,handletextpad=.8,borderaxespad=0.,fontsize=8.1)
 fig.text(.5,3.4/H,"Full amplitude = 22 m vertical display offset (not a physical depth change).",ha="center",va="center",fontsize=7.4)
 save(fig,5,"Actual_Potential_and_Data_Adjoint","Effects of source-axis weakening on the true data potential")
 rs=csvread(r/"layer_common_slice_values.csv","graph_layer_slice")
 audit=json.loads(read(r/"layer_common_slice_audit.json","graph_layer_slice_audit").read_text())
 d2=sorted({float(v["d2_m"]) for v in rs});dv=sorted({float(v["dv_km_s"]) for v in rs})
 fields={}
 for m in M:
  field=np.full((len(dv),len(d2)),np.nan)
  for v in rs:field[int(v["dv_index"]),int(v["d2_index"])]=float(v["normalized_"+m])
  assert np.isfinite(field).all() and field.min()>0;fields[m]=np.log10(field)
 vmin=float(np.floor(min(v.min() for v in fields.values())));vmax=float(np.ceil(max(v.max() for v in fields.values())))
 fig,A,H,_,_=square_grid(2,2,top=11,bottom=39,left=15,right=8,gap=19,vgap=21)
 for i,m in enumerate(M):
  ax=A[i]
  # Draw a level-set representation only inside the actually sampled domain.
  # This piecewise bilinear display interpolation preserves every original value and cannot
  # create an overshoot beyond the corner samples of a grid cell. No forward solve is done.
  grid=RegularGridInterpolator((np.asarray(dv)*1000,np.asarray(d2)),fields[m],method="linear",bounds_error=True)
  X0,Z0=np.meshgrid(d2,np.asarray(dv)*1000)
  nodes=np.column_stack((Z0.ravel(),X0.ravel()))
  assert np.allclose(grid(nodes).reshape(fields[m].shape),fields[m],rtol=0.,atol=1e-13)
  xx=np.unique(np.r_[np.linspace(d2[0],d2[-1],301),d2])
  zz=np.unique(np.r_[np.linspace(dv[0]*1000,dv[-1]*1000,301),np.asarray(dv)*1000])
  X,Z=np.meshgrid(xx,zz);F=grid(np.column_stack((Z.ravel(),X.ravel()))).reshape(X.shape)
  assert float(F.min())>=float(fields[m].min())-1e-12 and float(F.max())<=float(fields[m].max())+1e-12
  im=ax.contourf(X,Z,F,levels=np.linspace(vmin,vmax,57),cmap="jet",norm=Normalize(vmin,vmax),antialiased=False)
  c_levels=[q for q in (-4,-3,-2,-1,-.5,0) if F.min()<q<F.max()]
  background_levels=[q for q in c_levels if q not in (-1,-.5)]
  if background_levels: ax.contour(X,Z,F,levels=background_levels,colors=[BLACK],linewidths=.48,alpha=.78,linestyles="solid")
  for level,where in [(-1,(156,478)),(-.5,(202,325))]:
   if level in c_levels:
    cs=ax.contour(X,Z,F,levels=[level],colors=[BLACK],linewidths=.48,alpha=.78,linestyles="solid")
    ax.clabel(cs,manual=[where],inline=True,fontsize=7.5,fmt="%g")
  # Small low-contrast marks indicate exactly the 120 real evaluation points, NOT interpolants.
  ax.scatter(X0,Z0,s=3.5,c=BLACK,alpha=.20,edgecolors="none",zorder=4)
  ax.set_xlim(d2[0],d2[-1]);ax.set_ylim(dv[0]*1000,dv[-1]*1000)
  ax.plot([150],[400],marker="*",ls="None",color=WHITE,markeredgecolor=BLACK,markeredgewidth=.65,ms=8,zorder=6)
  others=[v for v in audit["sampled_landscapes"][m]["sampled_minima"] if abs(v["d2_m"]-150)>1e-10 or abs(v["dv_km_s"]-.4)>1e-10]
  ax.plot([v["d2_m"] for v in others],[v["dv_km_s"]*1000 for v in others],ls="None",marker="o",markerfacecolor="none",markeredgecolor=BLACK,markeredgewidth=2.1,ms=5,clip_on=False,zorder=6)
  ax.plot([v["d2_m"] for v in others],[v["dv_km_s"]*1000 for v in others],ls="None",marker="o",markerfacecolor="none",markeredgecolor=WHITE,markeredgewidth=.9,ms=5,clip_on=False,zorder=7)
  ax.set(xlabel="Second interface depth (m)",ylabel="Contrast (m/s)");fixed(ax,x=(140,170,200,230),y=(100,250,400,550));label(ax,i,LAB[m])
 ca=fig.add_axes([.19,21/H,.62,2.7/H]);cb=fig.colorbar(im,cax=ca,orientation="horizontal",ticks=np.linspace(vmin,vmax,5));cb.set_label(r"$\log_{10}$(native normalized objective)")
 shared_legend(fig,H,[Line2D([],[],color=BLACK,label="True slice point",ls="None",marker="*",markerfacecolor=WHITE,markeredgecolor=BLACK,ms=7),Line2D([],[],color=BLACK,label="Other sampled minimum",ls="None",marker="o",markerfacecolor="none",markeredgecolor=BLACK,markeredgewidth=1.1,ms=5),Line2D([],[],color=BLACK,label="Sampled node",ls="None",marker=".",alpha=.45,ms=5)],ncol=3,mm=3,fs=8.0)
 MODELS["figure6_shared_log10_scale"]={"vmin":vmin,"vmax":vmax,"colormap":"jet","sampled_values_per_method":int(len(d2)*len(dv)),"field_sha256":{m:hashlib.sha256(fields[m].tobytes()).hexdigest() for m in M},"markers":"original white outlined local minima and outlined star unchanged; faint lattice marks denote measured nodes","interpolation":"piecewise bilinear in log10 normalized objective on original 12x10 sampled grid; domain only, no extrapolation; each original node preserved; no cell overshoot; contour levels shared","raw_samples_per_method":120}
 save(fig,6,"Three_Layer_Common_Slice","Common physical two-parameter objective slices")

def model(p,role):
 d=pd(p,role);x=d["x"];z=d["z"]
 dx=float(x[1]-x[0]);dz=float(z[1]-z[0])
 assert np.allclose(np.diff(x),dx) and np.allclose(np.diff(z),dz)
 arr={k:d[k] for k in ("truth","initial")}
 arr.update({m:d["velocity_"+m] for m in M})
 assert all(a.shape==(len(z),len(x)) and np.isfinite(a).all() for a in arr.values())
 info={"source":p.name,"sha256":sha(p),"grid_shape":list(arr["truth"].shape),"array_bytes":{},"accepted_steps":{}}
 for k,a in arr.items():info["array_bytes"][k]={"dtype":str(a.dtype),"sha256":hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),"min":float(a.min()),"max":float(a.max())}
 for m in M:info["accepted_steps"][m]=int(d["step_"+m])
 MODELS[role]=info
 return {"x":x,"z":z,"extent":(float(x[0]-dx/2),float(x[-1]+dx/2),float(z[-1]+dz/2),float(z[0]-dz/2)),"a":arr,"role":role}
def ssim(a,b,R):
 a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
 ux,uy=uniform_filter(a,size=7),uniform_filter(b,size=7);k=49/48
 vx=k*(uniform_filter(a*a,size=7)-ux*ux);vy=k*(uniform_filter(b*b,size=7)-uy*uy);vxy=k*(uniform_filter(a*b,size=7)-ux*uy)
 c1=(.01*R)**2;c2=(.03*R)**2
 return float(((2*ux*uy+c1)*(2*vxy+c2)/((ux*ux+uy*uy+c1)*(vx+vy+c2)))[3:-3,3:-3].mean())
def lims(scopes,lim):
 vals=[a for s in scopes for a in s["a"].values()]
 real=(min(float(a.min()) for a in vals),max(float(a.max()) for a in vals))
 outside=sum(int(np.count_nonzero((a<lim[0])|(a>lim[1]))) for a in vals)
 assert outside==0,(lim,real,outside)
 return {"limits_m_s":list(lim),"true_combined_extrema_m_s":list(real),"out_of_scale_cells":outside,"normalization":"linear","colormap":"jet","physical_grid_unchanged":True,"display_interpolation":"bilinear"}
def draw_map(ax,s,key,lim,xloc,yloc,*,scale=1.,xt=True,yt=True):
 ax.imshow(s["a"][key],origin="upper",extent=np.array(s["extent"])/scale,norm=Normalize(*lim),cmap="jet",interpolation="bilinear",interpolation_stage="data",resample=True,aspect="equal")
 ax.set_xticks(xloc);ax.set_yticks(yloc);ax.tick_params(labelbottom=xt,labelleft=yt,labelsize=8)
 fmt(ax)
 return ax.images[0]
def cbar(fig,H,im,ticks,mm=7):
 ca=fig.add_axes([.18,mm/H,.64,2.9/H])
 cb=fig.colorbar(im,cax=ca,orientation="horizontal",ticks=ticks)
 cb.set_label("Velocity (m/s)",labelpad=2);cb.ax.tick_params(labelsize=8.2)
 return cb
def make_models(layer,circle,square,marm):
 L=model(layer,"three_layer");S=model(circle,"circle");Q=model(marm,"marmousi")
 ss=[]
 for p in sorted(square.glob("*.npz")):ss.append((p.stem,model(p,"square_"+p.stem)))
 order=["formal_clean","formal05_s31211","formal05_s31212","formal05_s31213","formal10_s31221","formal10_s31222","formal10_s31223"]
 assert {p for p,s in ss}==set(order),[p for p,s in ss]
 sch=dict(ss);ss=[sch[k] for k in order]
 # Both value equality and exact original array-byte hash equality are required.
 ref=ss[0]
 for k in ("truth","initial"):
  a=ref["a"][k]
  for s in ss:
   b=s["a"][k];assert a.dtype==b.dtype and np.array_equal(a,b) and a.tobytes()==b.tobytes()
 for s in ss:assert np.array_equal(s["x"],ref["x"]) and np.array_equal(s["z"],ref["z"])
 MODELS["square_reference_equality"]={"trial_count":7,"truth":{"byte_equal":True,"array_equal":True,"sha256":hashlib.sha256(ref["a"]["truth"].tobytes()).hexdigest()},"initial":{"byte_equal":True,"array_equal":True,"sha256":hashlib.sha256(ref["a"]["initial"].tobytes()).hexdigest()}}
 jet=(1800.,2450.)
 MODELS["circle_shared_scale"]=lims([S],jet)
 MODELS["square_shared_scale"]=lims(ss,jet)
 # A true zero-clip check across reference and all four reconstructions including the removed independent Marmousi reference figure.
 marl=(1000.,4900.)
 MODELS["marmousi_shared_scale"]=lims([Q],marl)
 print("MODEL_AUDIT_CIRCLE_SQUARE",MODELS["circle_shared_scale"],MODELS["square_shared_scale"],MODELS["square_reference_equality"],flush=True)
 # Figure 7: true/initial layer profile and method errors, identical square axes.
 fig,A,H,_,_=square_grid(1,2,top=11,bottom=23,left=15,right=8,gap=19)
 a,b=A;x=L["a"];ix=len(L["x"])//2;z=L["z"]
 a.plot(x["truth"][:,ix],z,color=BLACK,lw=1.5,label="True");a.plot(x["initial"][:,ix],z,color=ROSE,lw=1.4,ls="--",label="Initial")
 a.legend(loc="lower left",frameon=False,fontsize=8.4,handlelength=1.2)
 a.set(xlabel="Velocity (m/s)",ylabel="Depth (m)",ylim=(z[-1],z[0]))
 a.xaxis.set_major_locator(MaxNLocator(4));fixed(a,y=(0,100,200,290));label(a,0,"Reference profiles")
 for m in M:series(b,m,x[m][:,ix]-x["truth"][:,ix],z)
 b.axvline(0,color=BLACK,ls=":",lw=.75);b.set(xlabel="Signed error (m/s)",ylabel="Depth (m)",ylim=(z[-1],z[0]));b.xaxis.set_major_locator(MaxNLocator(4));fixed(b,y=(0,100,200,290));label(b,1,"Reconstruction minus truth")
 shared_legend(fig,H,method_handles(),mm=3);save(fig,7,"Three_Layer_Profiles","Three-layer reconstruction profiles")
 # Figure 8: contiguous 2x3 panels, identical physical image dimensions.
 ratio=(S["extent"][2]-S["extent"][3])/(S["extent"][1]-S["extent"][0])
 fig,A,H,_,_=square_grid(2,3,top=10,bottom=26,left=14,right=6,gap=6,vgap=11,ratio=ratio)
 for i,k in enumerate(("truth","initial",*M)):
  ax=A[i];im=draw_map(ax,S,k,jet,[0,150,300],[0,150,290],xt=i>=3,yt=i%3==0)
  label(ax,i,{"truth":"True","initial":"Initial"}.get(k,LAB.get(k)))
  if i>=3:ax.set_xlabel("Distance (m)")
  if i%3==0:ax.set_ylabel("Depth (m)")
 cbar(fig,H,im,[1800,1950,2100,2250,2400,2450],mm=9)
 save(fig,8,"Circle_Models","Circular anomaly reconstruction")
 # Figure 9: fixed center rows/columns, common full velocity range for physical traces.
 fig,A,H,_,_=square_grid(1,2,top=11,bottom=23,left=15,right=8,gap=19)
 iz=len(S["z"])//2;ix=len(S["x"])//2
 for i,(ax,xx,sel,t,xt) in enumerate([(A[0],S["x"],lambda v:v[iz,:],f"z = {S['z'][iz]:g} m",(0,100,200,300,390)),(A[1],S["z"],lambda v:v[:,ix],f"x = {S['x'][ix]:g} m",(0,75,150,225,290))]):
  ax.plot(xx,sel(S["a"]["truth"]),color=BLACK,lw=1.5)
  ax.plot(xx,sel(S["a"]["initial"]),color=ROSE,lw=1.3,ls="--")
  for m in M:series(ax,m,xx,sel(S["a"][m]))
  ax.set(xlim=(xx[0],xx[-1]),ylim=(1940,2420),xlabel="Distance (m)" if i==0 else "Depth (m)",ylabel="Velocity (m/s)");fixed(ax,x=xt,y=(1950,2100,2250,2400));label(ax,i,t)
 shared_legend(fig,H,[lh(BLACK,"True"),lh(ROSE,"Initial","--"),*method_handles()],ncol=6,mm=3,fs=8.2)
 save(fig,9,"Circle_Central_Sections","Central circular-anomaly sections")
 # Figures 10 and 11: two method pairs × 7 exact noise conditions plus two common references.
 ratio=(ref["extent"][2]-ref["extent"][3])/(ref["extent"][1]-ref["extent"][0])
 trial_names=["Noise-free","Noise 5% (R1)","Noise 5% (R2)","Noise 5% (R3)","Noise 10% (R1)","Noise 10% (R2)","Noise 10% (R3)"]
 coverage=[]
 for jj,mm in enumerate([M[:2],M[2:]]):
  fig,A,H,_,_=square_grid(4,4,top=14,bottom=29,left=13,right=5,gap=4,vgap=13,ratio=ratio)
  panels=[(ref,"truth","True"),(ref,"initial","Initial")]
  for s,name in zip(ss,trial_names):
   for m in mm:panels.append((s,m,LAB[m]+"\n"+name));coverage.append((s["role"],m))
  assert len(panels)==16
  for i,(ax,(s,k,t)) in enumerate(zip(A,panels)):
   im=draw_map(ax,s,k,jet,[0,150,300],[0,150,290],xt=i>=12,yt=i%4==0)
   ax.set_title(t,loc="center",fontsize=8.4,pad=3)
   if i%4==0:ax.set_ylabel("Depth (m)",fontsize=8.6)
   if i>=12:ax.set_xlabel("Distance (m)",fontsize=8.6)
  cbar(fig,H,im,[1800,1950,2100,2250,2400,2450],mm=10)
  save(fig,10+jj,"SquareNoise_"+("_".join(mm)),"Seven square-noise cases, "+" and ".join(mm))
 assert len(coverage)==28 and len(set(coverage))==28
 MODELS["square_presentation_coverage"]={"unique_method_case_pairs":28,"pairs":coverage,"panels_per_figure":16,"reference_panels_per_figure":2,"model_panels_per_figure":14,"display_realization_to_original_case":dict(zip(trial_names,order)),"same_realization_shared_by_all_methods":True}
 # Figure 12: all individually evaluated noise cases; no averaging or reselecting.
 mask=np.zeros(ref["a"]["truth"].shape,bool);mask[24:35,34:45]=True;assert int(mask.sum())==121
 fig,A,H,_,_=square_grid(1,2,top=11,bottom=27,left=15,right=8,gap=19)
 vals={}
 for i,ax in enumerate(A):
  for j,m in enumerate(M):
   v=np.array([np.sqrt(np.mean((s["a"][m]-s["a"]["truth"])[mask]**2)) if i else np.sqrt(np.mean((s["a"][m]-s["a"]["truth"])**2)) for s in ss])
   vals[(i,m)]=v.tolist()
   ax.scatter(np.arange(7)+(j-1.5)*.14,v,c=C[m],marker=MK[m],s=27,edgecolors=WHITE,linewidths=.4,zorder=4)
  ax.axvline(.5,color=BLACK,ls=":",lw=.7);ax.axvline(3.5,color=BLACK,ls=":",lw=.7);ax.set(xlim=(-.65,6.65),xlabel="Noise level",ylabel="RMSE (m/s)");ax.set_xticks(range(7),["Clean\n0%","R1","R2\n5%","R3","R1","R2\n10%","R3"]);label(ax,i,("All cells","Square centre")[i])
 maxv=max(max(v) for v in vals.values());lmax=np.ceil(maxv/20)*20
 for ax in A:ax.set_ylim(0,lmax);fixed(ax,y=np.linspace(0,lmax,5))
 shared_legend(fig,H,[Line2D([],[],color=C[m],marker=MK[m],ls="None",markeredgecolor=WHITE,markeredgewidth=.4,ms=5,label=LAB[m]) for m in M],mm=3);save(fig,12,"Square_RMSE_by_Realization","Noise-conditioned quantitative results")
 ratio=(Q["extent"][2]-Q["extent"][3])/(Q["extent"][1]-Q["extent"][0])
 fig,A,H,aw,ah=square_grid(3,2,top=11,bottom=26,left=15,right=8,gap=19,vgap=12,ratio=38/64)
 scores={}
 ref_scores={}
 panels=("truth","initial",*M)
 for i,key in enumerate(panels):
  ax=A[i];im=draw_map(ax,Q,key,marl,[0,5,10,15],[0,1.75,3.5],scale=1000,xt=i>=4,yt=i%2==0)
  ax.set_aspect("auto")
  value=ssim(Q["a"][key],Q["a"]["truth"],float(np.ptp(Q["a"]["truth"])))
  if key in ("truth","initial"):
   ref_scores[key]=value
   name={"truth":"True model","initial":"Initial model"}[key]
  else:
   scores[key]=value
   name=LAB[key]
  title=f"{name} (SSIM = {value:.4f})"
  ax.set_title(title,pad=4)
  if i>=4:ax.set_xlabel("Distance (km)")
  if i%2==0:ax.set_ylabel("Depth (km)")
 MODELS["marmousi_presentation"]={"displayed_models":list(panels),"reference_panels":2,"SSIM":scores,"reference_SSIM":ref_scores,"native_grid_shape":list(Q["a"]["truth"].shape),"physical_height_to_width":ratio,"physical_width_to_height":1/ratio,"display_aspect":"six identical 64x38 mm panels; original physical coordinates, display-only vertical stretching","vertical_exaggeration":(ah/aw)/ratio,"canvas_mm":[W,H],"panel_mm":[aw,ah],"panel_gap_mm":[19,12],"physical_grid_unchanged":True}
 cbar(fig,H,im,[1000,2000,3000,4000,4900],mm=8)
 save(fig,13,"Marmousi_Four_Methods","True, initial and four reconstructed Marmousi velocities")

def additions(d):
 rs=csvread(d/"marmousi_fixed_profiles.csv","marmousi_fixed_profiles")
 fig,A,H,_,_=square_grid(1,3,top=11,bottom=26,left=14,right=5,gap=14)
 xs=sorted({float(v["x_m"]) for v in rs});assert xs==[4250.,8500.,12750.]
 for i,xx in enumerate(xs):
  ax=A[i];z=[v for v in rs if float(v["x_m"])==xx];depth=f(z,"z_m")/1000
  ax.axhspan(2,3.5,color="#e6f1fa",zorder=0)
  ax.plot(f(z,"initial_m_s")/1000,depth,color=ROSE,ls="--",lw=1.25)
  for m in M:series(ax,m,f(z,m+"_m_s")/1000,depth)
  ax.plot(f(z,"truth_m_s")/1000,depth,color=BLACK,lw=1.5,zorder=6)
  ax.set(xlim=(1,5),ylim=(3.5,0),xlabel="Velocity (km/s)",ylabel="Depth (km)");fixed(ax,x=(1,2,3,4,5),y=(0,1,2,3));label(ax,i,f"x = {xx/1000:g} km")
 shared_legend(fig,H,[lh(BLACK,"True"),lh(ROSE,"Initial","--"),*method_handles()],ncol=6,mm=2,fs=8.1)
 save(fig,14,"Marmousi_Fixed_Profiles","Vertical velocity profiles at fixed horizontal locations")
 lay=csvread(d/"three_layer_accepted_history.csv","three_layer_accepted_history")
 cir=csvread(d/"circle_persistence_history.csv","circle_persistence_history")
 end=csvread(d/"confirmed_and_budget_ratios.csv","confirmed_and_budget_ratios")
 fig,A,H,_,_=square_grid(2,2,top=11,bottom=24,left=15,right=8,gap=19,vgap=19)
 a,b,c,e=A
 for m in M:
  g=[v for v in lay if v["method"]==m]
  for p in dict.fromkeys(v["stage"] for v in g):
   s=[v for v in g if v["stage"]==p];xx,yy=f(s,"accepted_step"),f(s,"RMSE_m_s")
   series(a,m,xx,yy);a.scatter(xx[-1],yy[-1],s=21,color=C[m],marker=MK[m],zorder=5)
 a.set(xlabel="Accepted updates",ylabel="Model RMSE (m/s)",yscale="log",xlim=(0,89))
 fixed(a,x=(0,20,40,60,80),y=(.1,1,10,100));label(a,0,"Three-layer")
 for m in M:
  s=[v for v in cir if v["method"]==m];xx,yy=f(s,"accepted_step"),f(s,"max_last20_window_normalized_ratio");stop=int(s[0]["first_confirmed_step"]);k=np.flatnonzero(xx==stop)[0]
  series(b,m,xx[xx<=stop],yy[xx<=stop])
  if (xx>stop).any():b.plot(xx[xx>=stop],yy[xx>=stop],color=C[m],ls=":",lw=1.05)
  b.scatter(xx[k],yy[k],s=24,marker=MK[m],c=C[m],zorder=5);b.scatter(xx[-1],yy[-1],s=22,marker=MK[m],facecolors=WHITE,edgecolors=C[m],zorder=5)
 b.axhline(1,color=BLACK,ls="--",lw=.8);b.axvline(300,color=BLACK,ls=":",lw=.8);b.set(xlabel="Accepted updates",ylabel="Confirmation ratio",yscale="log",xlim=(20,310));fixed(b,x=(50,100,150,200,250,300),y=(1,10,100));label(b,1,"Circle")
 q=[float(v["ratio"]) for v in end];maxr=max(1.2,max(q)*1.12)
 for j,(ax,case,cap,xlim,xt) in enumerate([(c,"Square",600,(300,625),(300,400,500,600)),(e,"Marmousi",300,(255,306),(260,270,280,290,300))],2):
  s=[v for v in end if v["case"]==case]
  for m in M:
   for phase in ("first","cap"+str(cap)):
    v=[w for w in s if w["method"]==m and w["phase"]==phase]
    ax.scatter(f(v,"step"),f(v,"ratio"),marker=MK[m],s=24 if phase=="first" else 18,facecolors=C[m] if phase=="first" else WHITE,edgecolors=C[m],linewidths=.9,zorder=5 if phase=="first" else 4)
  ax.axhline(1,color=BLACK,ls="--",lw=.85);ax.axvline(cap,color=BLACK,ls=":",lw=.8);ax.set(xlabel="Accepted updates",ylabel="Confirmation ratio",xlim=xlim,ylim=(0,maxr));fixed(ax,x=xt,y=(0,.5,1));label(ax,j,case)
  ax.text(.04,.08,"Filled: first hit\nOpen: budget",transform=ax.transAxes,fontsize=8,color=BLACK)
 shared_legend(fig,H,method_handles(True)+[lh(BLACK,"Criterion = 1","--")],ncol=5,mm=3,fs=8.1)
 save(fig,15,"Stopping_Evidence","Evidence for original native and retrospective persistent stopping")

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--layer",required=True,type=Path);p.add_argument("--circle",required=True,type=Path);p.add_argument("--square",required=True,type=Path);p.add_argument("--marmousi",required=True,type=Path)
 p.add_argument("--graph",required=True,type=Path);p.add_argument("--wave",required=True,type=Path);p.add_argument("--presentation-data",required=True,type=Path)
 p.add_argument("--out",type=Path,default=P);args=p.parse_args()
 global OUT
 OUT=args.out/"figures";OUT.mkdir(parents=True,exist_ok=True)
 font=activate()
 make_wave(args.wave);make_graph(args.graph);make_models(args.layer,args.circle,args.square,args.marmousi);additions(args.presentation_data)
 assert len(FIGS)==15
 assert len(FIGS[12]["axes_meta"])==7
 assert MODELS["marmousi_presentation"]["reference_panels"]==2
 fields=["figure_number","source_package","original_relative_stem","final_figure_stem","pdf_SHA256","png_SHA256","width_mm","png_dpi","embedded_font_families","min_visible_text_margin_pt"]
 with (args.out/"FIGURE_INDEX.csv").open("w",newline="") as f0:
  w=csv.DictWriter(f0,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(FIGS)
 book=fitz.open()
 for q in FIGS:
  book.insert_pdf(fitz.open(OUT/(q["final_figure_stem"]+".pdf")))
 book.set_toc([[1,q["title"],q["figure_number"]] for q in FIGS])
 prev=args.out/"FWI_SecondPaper_15_Figures_Final_Review.pdf";book.save(prev,garbage=3,deflate=True)
 audit={"style":{"font":font,"method_colors":C,"dpi":DPI,"width_mm":W,"minor_ticks":"disabled all axes","body_figure_count":15,"Marmousi_reference_figure_removed_from_body_only":True,"Marmousi_true_and_initial_embedded_in_figure_13":True},"sources":SOURCES,"models":MODELS,"figures":FIGS,"preview":{"sha256":sha(prev),"bytes":prev.stat().st_size}}
 (args.out/"RENDER_AUDIT_R5.json").write_text(json.dumps(audit,indent=2)+"\n")
 print("SUCCESS exact 15 figure pairs and preview",preview_info if False else audit["preview"])
if __name__=="__main__":main()
