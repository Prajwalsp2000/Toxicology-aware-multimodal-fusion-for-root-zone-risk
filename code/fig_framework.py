import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os; os.makedirs("figures",exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"savefig.dpi":300})
fig,ax=plt.subplots(figsize=(7,3.3)); ax.set_xlim(0,10); ax.set_ylim(0,4.6); ax.axis("off")
L1="#cce3fd"; L2="#9dc8f7"; DK="#1757ac"; TXT="#191919"
def box(x,y,w,h,t,fc,tc=TXT,fs=7.5,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.08",fc=fc,ec="white",lw=1.5))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",color=tc,fontsize=fs,fontweight="bold" if bold else "normal",wrap=True)
def arrow(x1,y1,x2,y2): ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color="#666666",lw=1))
heads=[(0.05,"Layer 1\nData sources"),(2.15,"Layer 2\nQuality and\nharmonisation"),(4.25,"Layer 3\nKnowledge-guided\nfusion"),(6.35,"Layer 4\nUncertainty"),(8.25,"Layer 5\nRisk output")]
for x,t in heads: ax.text(x+0.8,4.35,t,ha="center",va="top",fontsize=7.5,color=TXT,fontweight="bold")
mods=["M1 Proximal sensing\n(pXRF-type elements)","M2 Mineralogy\nand organic carbon","M3 Context\n(land cover, location)","M4 Geogenic baseline\n(subsoil chemistry)"]
for i,t in enumerate(mods[::-1]): box(0.05,0.15+i*0.85,1.7,0.72,t,L1,fs=6.8)
box(2.15,0.15,1.7,3.27,"Censored values\n(<LOD → LOD/2)\n\nUnit harmonisation\n\nMissing-modality\nmasks\n\nSpatial blocking",L1,fs=6.8)
box(4.25,2.0,1.7,1.42,"Toxicology\n• threshold values\n• baseline toxic units\n• sorption proxies",L2,fs=6.8)
box(4.25,0.15,1.7,1.7,"Ordinal fusion model\nmonotone in baseline\ntoxic units;\nmodality dropout\nin training",DK,tc="white",fs=6.8)
box(6.35,0.15,1.6,3.27,"Class-conditional\nsplit conformal\nprediction\n\nPrediction set\nwith 90% coverage\nper class",L1,fs=6.8)
box(8.25,2.0,1.7,1.42,"Graded risk\nLow / Moderate / High\n+ prediction set",DK,tc="white",fs=6.8)
box(8.25,0.15,1.7,1.7,"Explanation\n• modality importance\n• geogenic vs\n  surface-enriched\n  attribution",L2,fs=6.8)
for i in range(4): arrow(1.77,0.51+i*0.85,2.13,0.51+i*0.85)
arrow(3.87,1.0,4.23,1.0); arrow(5.1,1.98,5.1,1.87); arrow(5.97,1.0,6.33,1.0); arrow(7.97,2.7,8.23,2.7); arrow(7.97,1.0,8.23,1.0)
fig.tight_layout(); fig.savefig("figures/Fig1_framework.png"); 
