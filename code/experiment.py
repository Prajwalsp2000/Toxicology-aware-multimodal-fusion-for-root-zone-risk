"""Ch07 case study: toxicology-aware multimodal fusion for root-zone (A-horizon) risk classes.
Data: USGS Data Series 801 (Smith et al. 2013). Thresholds: Finnish Government Decree 214/2007."""
import pandas as pd, numpy as np, json, warnings, time
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, recall_score, precision_score, cohen_kappa_score, confusion_matrix
warnings.filterwarnings("ignore")
import os; os.makedirs("results",exist_ok=True)
RNG=np.random.default_rng(42)
d=pd.read_csv("data/merged.csv",low_memory=False)

# ---------- labels (Finnish Decree 214/2007: threshold / lower guideline) ----------
TH={"As":5,"Cd":1,"Co":20,"Cr":100,"Cu":100,"Hg":0.5,"Ni":50,"Pb":60,"Sb":2,"Zn":200}
LG={"As":50,"Cd":10,"Co":100,"Cr":200,"Cu":150,"Hg":2,"Ni":100,"Pb":200,"Sb":10,"Zn":250}
d=d.dropna(subset=["A_"+e for e in TH]).reset_index(drop=True)
thr=np.column_stack([d["A_"+e]>=TH[e] for e in TH]).any(1)
lg =np.column_stack([d["A_"+e]>=LG[e] for e in TH]).any(1)
y=np.where(lg,2,np.where(thr,1,0)); d["risk"]=y
CLASSES=["Low","Moderate","High"]

# ---------- modalities ----------
d["LC"]=d["LandCover1"].astype("category").cat.codes.replace(-1,np.nan)
M={
 "M1 pXRF-proxy":["A_"+e for e in ["Al","Ca","Fe","K","Mg","Mn","Na","Ti","P","S","Sr","Rb","Ba"]],
 "M2 Mineralogy+C":["A_"+m for m in ["Quartz","Tot_K_fs","Tot_Plag","Tot_Flds","Tot_14A","Tot_10A","Kaolinit","Tot_Clay","Gibbsite","Calcite","Dolomite","Tot_Carb","Hornbl","Hematite","Goethite","Amorph","C_Tot","C_Org","C_Inorg"]],
 "M3 Context":["Latitude","Longitude","LC","A_top","A_bot"],
 "M4 Geogenic baseline":["C_"+e for e in TH]+["C_Fe","C_Al"],
}
# knowledge-guided features
for e in TH: d["bTU_"+e]=d["C_"+e]/TH[e]
bTU=["bTU_"+e for e in TH]
d["bTU_max"]=d[bTU].max(1); d["bTU_n"]=(d[bTU]>=1).sum(1)
d["sorp"]=d[["A_Tot_Clay","A_Amorph","A_Hematite","A_Goethite"]].sum(1,min_count=1)
KG=bTU+["bTU_max","bTU_n","sorp"]
ALL=sum(M.values(),[])
print("n sites",len(d),"class counts",np.bincount(y))

# spatial blocks 2x2 degrees
d["block"]=(np.floor(d.Latitude/2)).astype(int).astype(str)+"_"+(np.floor(d.Longitude/2)).astype(int).astype(str)
groups=d["block"].values
print("n blocks",d.block.nunique())

def hgb(cat_cols=None,cols=None,mono=None):
    cf=None
    if cols is not None:
        cf=[c=="LC" for c in cols]
        if not any(cf): cf=None
    return HGB(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,l2_regularization=1.0,
               class_weight="balanced",categorical_features=cf,monotonic_cst=mono,random_state=0)

def fit_multi(X,yy,cols): return hgb(cols=cols).fit(X,yy)

class Ordinal:
    """Frank & Hall ordinal decomposition; monotone(+1) on baseline toxic-unit features."""
    def __init__(self,cols): self.cols=cols
    def fit(self,X,yy):
        mono=[1 if c in bTU+["bTU_max","bTU_n"] else 0 for c in self.cols]
        self.m=[hgb(cols=self.cols,mono=mono).fit(X,(yy>=k).astype(int)) for k in (1,2)]
        return self
    def predict_proba(self,X):
        f1=self.m[0].predict_proba(X)[:,1]; f2=np.minimum(self.m[1].predict_proba(X)[:,1],f1)
        return np.column_stack([1-f1,f1-f2,f2])

def ds_combine(P_list,alphas):
    """Dempster's rule over singletons + ignorance (Theta). Each source: m(k)=a*p_k, m(Theta)=1-a."""
    K=P_list[0].shape[1]; n=P_list[0].shape[0]
    m=np.column_stack([alphas[0]*P_list[0],np.full(n,1-alphas[0])])
    for P,a in zip(P_list[1:],alphas[1:]):
        m2=np.column_stack([a*P,np.full(n,1-a)])
        new=np.zeros_like(m)
        for k in range(K):
            new[:,k]=m[:,k]*m2[:,k]+m[:,k]*m2[:,K]+m[:,K]*m2[:,k]
        new[:,K]=m[:,K]*m2[:,K]
        conflict=1-new.sum(1)
        m=new/(1-conflict)[:,None]
    return m[:,:K]+m[:,[K]]/K   # pignistic

def metrics(yt,P):
    yp=P.argmax(1)
    return dict(macroF1=f1_score(yt,yp,average="macro"),balAcc=balanced_accuracy_score(yt,yp),
                High_recall=recall_score(yt,yp,labels=[2],average="macro",zero_division=0),
                High_precision=precision_score(yt,yp,labels=[2],average="macro",zero_division=0),
                QWK=cohen_kappa_score(yt,yp,weights="quadratic"))

def mask(X,cols,drop):
    X=X.copy()
    for mname in drop:
        for c in M[mname]:
            if c in X.columns: X[c]=np.nan
    if "M4 Geogenic baseline" in drop:
        for c in KG[:-1]: 
            if c in X.columns: X[c]=np.nan
    if "M2 Mineralogy+C" in drop and "sorp" in X.columns: X["sorp"]=np.nan
    return X

def conformal_sets(Pcal,ycal,Ptest,alpha=0.1):
    """Mondrian (class-conditional) split conformal, LAC score 1-p_y."""
    q=np.zeros(3)
    for k in range(3):
        s=1-Pcal[ycal==k,k]; n=len(s)
        lvl=min(1.0,np.ceil((n+1)*(1-alpha))/n) if n>0 else 1.0
        q[k]=np.quantile(s,lvl,method="higher") if n>0 else 1.0
    return (1-Ptest)<=q[None,:]

outer=GroupKFold(n_splits=5)
OOF={}; res=[]; conf_rows=[]; perm_rows=[]; miss_rows=[]
FEAT_KG=ALL+KG
t0=time.time()
for fold,(tr,te) in enumerate(outer.split(d,y,groups)):
    Dtr,Dte=d.iloc[tr],d.iloc[te]; ytr,yte=y[tr],y[te]
    preds={}
    # single modality
    for mn,cols in M.items():
        preds[mn]=fit_multi(Dtr[cols],ytr,cols).predict_proba(Dte[cols])
    # early fusion
    ef=fit_multi(Dtr[ALL],ytr,ALL); preds["Early fusion"]=ef.predict_proba(Dte[ALL])
    # inner OOF for stacking + DS reliabilities
    inner=GroupKFold(n_splits=5); oof={mn:np.zeros((len(tr),3)) for mn in M}
    for itr,ite in inner.split(Dtr,ytr,groups[tr]):
        for mn,cols in M.items():
            oof[mn][ite]=fit_multi(Dtr.iloc[itr][cols],ytr[itr],cols).predict_proba(Dtr.iloc[ite][cols])
    Ztr=np.hstack([np.log(oof[mn]+1e-6) for mn in M]); Zte=np.hstack([np.log(preds[mn]+1e-6) for mn in M])
    st=LogisticRegression(max_iter=2000,class_weight="balanced",C=1.0).fit(Ztr,ytr)
    preds["Late fusion (stacking)"]=st.predict_proba(Zte)
    alphas=[balanced_accuracy_score(ytr,oof[mn].argmax(1)) for mn in M]
    preds["Evidence fusion (Dempster-Shafer)"]=ds_combine([preds[mn] for mn in M],alphas)
    # knowledge-guided ordinal fusion
    kg=Ordinal(FEAT_KG).fit(Dtr[FEAT_KG],ytr); preds["Knowledge-guided ordinal fusion"]=kg.predict_proba(Dte[FEAT_KG])
    # modality-dropout training (robustness variant)
    aug=[Dtr]; yaug=[ytr]
    for drop in (["M2 Mineralogy+C"],["M4 Geogenic baseline"],["M2 Mineralogy+C","M4 Geogenic baseline"]):
        idx=RNG.choice(len(Dtr),size=len(Dtr)//3,replace=False)
        aug.append(mask(Dtr.iloc[idx],FEAT_KG,drop)); yaug.append(ytr[idx])
    kgd=Ordinal(FEAT_KG).fit(pd.concat(aug)[FEAT_KG],np.concatenate(yaug))
    preds["KG ordinal + modality dropout"]=kgd.predict_proba(Dte[FEAT_KG])
    for name,P in preds.items():
        OOF.setdefault(name,np.zeros((len(d),3)))[te]=P
        r=metrics(yte,P); r.update(model=name,fold=fold); res.append(r)
    # missing-modality test
    for drop in ([],["M2 Mineralogy+C"],["M4 Geogenic baseline"],["M2 Mineralogy+C","M4 Geogenic baseline"],["M1 pXRF-proxy"]):
        lab="none" if not drop else " + ".join(x.split(" ")[0] for x in drop)
        for name,mdl,cols,isord in [("Early fusion",ef,ALL,False),("Knowledge-guided ordinal fusion",kg,FEAT_KG,True),("KG ordinal + modality dropout",kgd,FEAT_KG,True)]:
            Xm=mask(Dte[cols],cols,drop); P=mdl.predict_proba(Xm)
            r=metrics(yte,P); r.update(model=name,missing=lab,fold=fold); miss_rows.append(r)
    # grouped permutation importance (KG model)
    base=f1_score(yte,kg.predict_proba(Dte[FEAT_KG]).argmax(1),average="macro")
    groups_perm=dict(M); groups_perm["Knowledge features"]=KG
    for gname,gcols in groups_perm.items():
        drops=[]
        for rep in range(5):
            Xp=Dte[FEAT_KG].copy(); perm=RNG.permutation(len(Xp))
            Xp[gcols]=Xp[gcols].values[perm]
            drops.append(base-f1_score(yte,kg.predict_proba(Xp).argmax(1),average="macro"))
        perm_rows.append(dict(group=gname,fold=fold,drop=np.mean(drops)))
    # conformal: refit on train minus spatial calibration blocks
    blocks=np.unique(groups[tr]); calb=RNG.choice(blocks,size=max(1,len(blocks)//5),replace=False)
    cal=np.isin(groups[tr],calb); fit_idx=~cal
    for name,maker,cols in [("Early fusion",lambda c:hgb(cols=c),ALL),("Knowledge-guided ordinal fusion",lambda c:Ordinal(c),FEAT_KG)]:
        mdl=maker(cols).fit(Dtr[cols][fit_idx],ytr[fit_idx])
        S=conformal_sets(mdl.predict_proba(Dtr[cols][cal]),ytr[cal],mdl.predict_proba(Dte[cols]),alpha=0.1)
        for i,ix in enumerate(te):
            conf_rows.append(dict(model=name,fold=fold,y=yte[i],LC=d.LandCover1.iloc[ix],covered=bool(S[i,yte[i]]),size=int(S[i].sum()),
                                  set="".join("LMH"[k] for k in range(3) if S[i,k])))
    print(f"fold {fold} done {time.time()-t0:.0f}s",flush=True)

R=pd.DataFrame(res); R.to_csv("results/fold_metrics.csv",index=False)
S=R.groupby("model")[["macroF1","balAcc","High_recall","High_precision","QWK"]].agg(["mean","std"]).round(3)
print(S.to_string())
S.to_csv("results/summary_metrics.csv")
MR=pd.DataFrame(miss_rows); MR.to_csv("results/missing_modality.csv",index=False)
print(MR.groupby(["model","missing"])[["macroF1","High_recall"]].mean().round(3).to_string())
PR=pd.DataFrame(perm_rows); PR.to_csv("results/modality_importance.csv",index=False)
print(PR.groupby("group")["drop"].agg(["mean","std"]).round(3).to_string())
CR=pd.DataFrame(conf_rows); CR.to_csv("results/conformal_sets.csv",index=False)
print(CR.groupby("model")[["covered","size"]].mean().round(3).to_string())
print(CR.groupby(["model","y"])[["covered","size"]].mean().round(3).to_string())
print(CR.groupby(["model","LC"])[["covered"]].agg(["mean","count"]).round(3).to_string())
np.save("results/oof_kg.npy",OOF["Knowledge-guided ordinal fusion"]); np.save("results/oof_early.npy",OOF["Early fusion"])
d[["SiteID","Latitude","Longitude","LandCover1","risk","block"]].to_csv("results/sites.csv",index=False)
for name in ["Early fusion","Knowledge-guided ordinal fusion"]:
    print(name); print(confusion_matrix(y,OOF[name].argmax(1)))
