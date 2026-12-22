import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, re
import os
D="data/Chemistry and mineralogy data/"
def load(f):
    raw=pd.read_excel(D+f,header=None)
    df=raw.iloc[14:].copy(); df.columns=raw.iloc[12].tolist()
    return df.dropna(how="all").reset_index(drop=True)
A=load("Appendix_3a_Ahorizon_18Sept2013.xls"); C=load("Appendix_4a_Chorizon_18Sept2013.xls")
def num(s, nd_zero=False):
    s=s.astype(str).str.strip()
    out=pd.to_numeric(s,errors="coerce")
    lt=s.str.match(r"^[<≤]")
    out[lt]=pd.to_numeric(s[lt].str.replace(r"^[<≤]","",regex=True),errors="coerce")/2
    if nd_zero: out[s=="N.D."]=0.0
    return out
meta=["SiteID","StateID","Latitude","Longitude","LandCover1","LandCover2"]
minerals=["Quartz","Tot_K_fs","Tot_Plag","Tot_Flds","Tot_14A","Tot_10A","Kaolinit","Tot_Clay","Gibbsite","Calcite","Dolomite","Tot_Carb","Hornbl","Hematite","Goethite","Amorph"]
elems=[c[2:] for c in A.columns if c.startswith("A_") and c[2:] not in minerals and c[2:] not in ("LabID","Depth")]
out=A[meta].copy()
for m in minerals: out["A_"+m]=num(A["A_"+m],nd_zero=True)
for e in elems: out["A_"+e]=num(A["A_"+e], nd_zero=e in("C_Inorg","C_Org"))
dep=A["A_Depth"].astype(str).str.extract(r"(\d+)-(\d+)").astype(float)
out["A_top"]=dep[0]; out["A_bot"]=dep[1]
Cm=C.set_index("SiteID")
for e in elems:
    out["C_"+e]=num(Cm.loc[out.SiteID,"C_"+e].reset_index(drop=True), nd_zero=e in("C_Inorg","C_Org"))
for m in minerals: out["C_"+m]=num(Cm.loc[out.SiteID,"C_"+m].reset_index(drop=True),nd_zero=True)
out.to_csv("data/merged.csv",index=False)
print(out.shape)
print(out[["A_As","A_Cd","A_Pb","A_Cu","A_Ni","A_Zn","A_Cr","A_Co","A_Hg","A_Sb"]].describe(percentiles=[.5,.9,.99]).round(2).to_string())
