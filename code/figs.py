import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.edgecolor":"#999999","axes.labelcolor":"#191919",
 "xtick.color":"#666666","ytick.color":"#666666","axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":300})
import os; os.makedirs("figures",exist_ok=True)
TXT="#191919"; TXT2="#666666"; GRID="#e6e6e6"
S1,S2,S3="#257de0","#f47230","#00b894"
ORD=["#84b9f3","#257de0","#0f4a96"]   # ordinal blue: Low, Moderate, High
sites=pd.read_csv("results/sites.csv")
# F1 map
fig,ax=plt.subplots(figsize=(6.5,3.8))
for k,lab,sz in [(0,"Low",6),(1,"Moderate",6),(2,"High",16)]:
    s=sites[sites.risk==k]
    ax.scatter(s.Longitude,s.Latitude,s=sz,c=ORD[k],edgecolors="white",linewidths=0.4 if k==2 else 0.2,label=f"{lab} (n = {len(s):,})",zorder=2+k)
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)"); ax.set_aspect(1.25)
ax.grid(color=GRID,lw=0.5,zorder=0); ax.legend(frameon=False,loc="lower left",fontsize=8,markerscale=1.5)
fig.tight_layout(); fig.savefig("figures/Fig2_risk_class_map.png"); plt.close()

# F2 model comparison
R=pd.read_csv("results/fold_metrics.csv")
order=["M3 Context","M2 Mineralogy+C","M1 pXRF-proxy","M4 Geogenic baseline","Late fusion (stacking)",
       "Evidence fusion (Dempster-Shafer)","KG ordinal + modality dropout","Early fusion","Knowledge-guided ordinal fusion"]
g=R.groupby("model")
fig,axs=plt.subplots(1,2,figsize=(7,3.6),sharey=True)
for ax,met,title in [(axs[0],"macroF1","Macro-F1"),(axs[1],"High_recall","Recall, High-risk class")]:
    m=g[met].mean().reindex(order); s=g[met].std().reindex(order)
    cols=[S1 if ("fusion" in o.lower() or "KG" in o) else "#9dc8f7" for o in order]
    ax.barh(range(len(order)),m,xerr=s,color=cols,height=0.62,error_kw=dict(ecolor=TXT2,lw=0.8,capsize=2))
    for i,v in enumerate(m): ax.text(v+s.iloc[i]+0.015,i,f"{v:.2f}",va="center",fontsize=7.5,color=TXT)
    ax.set_title(title,fontsize=9,color=TXT,loc="left"); ax.set_xlim(0,1.0); ax.grid(axis="x",color=GRID,lw=0.5); ax.set_axisbelow(True)
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels(order,fontsize=8)
fig.text(0.01,0.01,"Light bars: single modality. Dark bars: fusion. Error bars: ±1 SD over 5 spatial folds.",fontsize=7,color=TXT2)
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig("figures/Fig3_model_comparison.png"); plt.close()

# F3 missing modality
MR=pd.read_csv("results/missing_modality.csv")
conds=["none","M2","M4","M2 + M4","M1"]; condlab=["All present","No M2","No M4","No M2 + M4","No M1"]
models=[("Early fusion",S1),("Knowledge-guided ordinal fusion",S2),("KG ordinal + modality dropout",S3)]
fig,ax=plt.subplots(figsize=(6.5,3.2)); w=0.26; x=np.arange(len(conds))
for j,(mn,c) in enumerate(models):
    v=MR[MR.model==mn].groupby("missing").macroF1.mean().reindex(conds)
    ax.bar(x+(j-1)*w,v,width=w-0.03,color=c,label=mn)
ax.set_xticks(x); ax.set_xticklabels(condlab); ax.set_ylabel("Macro-F1"); ax.set_ylim(0,0.8)
ax.grid(axis="y",color=GRID,lw=0.5); ax.set_axisbelow(True); ax.legend(frameon=False,fontsize=7.5,ncol=3,loc="upper center",bbox_to_anchor=(0.5,1.12))
fig.tight_layout(); fig.savefig("figures/Fig5_missing_modality.png"); plt.close()

# F4 modality importance
PR=pd.read_csv("results/modality_importance.csv"); m=PR.groupby("group")["drop"].agg(["mean","std"]).sort_values("mean")
fig,ax=plt.subplots(figsize=(5.5,2.6))
ax.barh(range(len(m)),m["mean"],xerr=m["std"],color=S1,height=0.6,error_kw=dict(ecolor=TXT2,lw=0.8,capsize=2))
ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index,fontsize=8)
for i,v in enumerate(m["mean"]): ax.text(v+m["std"].iloc[i]+0.005,i,f"{v:.3f}",va="center",fontsize=7.5)
ax.set_xlabel("Drop in macro-F1 when the group is permuted"); ax.grid(axis="x",color=GRID,lw=0.5); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("figures/Fig4_modality_importance.png"); plt.close()

# F5 geogenic vs surface-enriched
d=pd.read_csv("data/merged.csv",low_memory=False)
TH={"As":5,"Cd":1,"Co":20,"Cr":100,"Cu":100,"Hg":0.5,"Ni":50,"Pb":60,"Sb":2,"Zn":200}
d=d.dropna(subset=["A_"+e for e in TH])
rows=[]
for e in TH:
    ex=d["A_"+e]>=TH[e]; both=ex&(d["C_"+e]>=TH[e]); n=int(ex.sum())
    rows.append((e,n,both.sum()/n,1-both.sum()/n))
T=pd.DataFrame(rows,columns=["el","n","geo","surf"]).sort_values("geo")
T.to_csv("results/geogenic_share.csv",index=False)
fig,ax=plt.subplots(figsize=(6,3.2)); y=np.arange(len(T))
ax.barh(y,T.geo,color=S1,height=0.62,label="Also above threshold in C horizon (geogenic)")
ax.barh(y,T.surf,left=T.geo+0.004,color=S2,height=0.62,label="Above threshold only in root zone (surface-enriched)")
ax.set_yticks(y); ax.set_yticklabels([f"{e}  (n = {n})" for e,n in zip(T.el,T.n)],fontsize=8)
ax.set_xlim(0,1.01); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.set_xlabel("Share of root-zone threshold exceedances")
ax.legend(frameon=False,fontsize=7.5,loc="upper center",bbox_to_anchor=(0.45,1.2),ncol=1)
fig.tight_layout(); fig.savefig("figures/Fig6_geogenic_vs_surface.png"); plt.close()
print(T.round(2).to_string())
