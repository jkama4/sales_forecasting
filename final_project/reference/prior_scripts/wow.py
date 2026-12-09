import pandas as pd,numpy as np,sys,warnings; warnings.filterwarnings("ignore")
from scipy.stats import poisson, nbinom, norm
from statsforecast import StatsForecast
from statsforecast.models import CrostonClassic, CrostonOptimized, TSB, ADIDA
D,CV=sys.argv[1],sys.argv[2]
tr=pd.read_csv(f"{D}/sales_train_validation_afcs2026.csv").set_index("id"); va=pd.read_csv(f"{D}/sales_test_validation_afcs2025.csv").set_index("id").loc[tr.index]
Y=np.hstack([tr.values,va.values]).astype(float); n=len(Y); ids=tr.index
cal=pd.read_csv(f"{D}/calendar_afcs2026.csv"); dates=pd.to_datetime(cal.date,format="%m/%d/%Y").values
first=np.argmax(Y>0,axis=1); ORIG=[1829,1857,1885,1913]; H=28
rmse=lambda A,F:np.sqrt(np.mean((A-F)**2))
def cls_at(O):
    c=[]
    for i in range(n):
        y=Y[i,first[i]:O]; nz=y[y>0]; c.append("smooth" if len(y)/max(len(nz),1)<1.32 else "sparse")
    return np.array(c)
FC={O:np.load(f"{CV}/fc_{O}.npy",allow_pickle=True).item() for O in ORIG}
out={}
for O in ORIG:
    lo=O-730; A=Y[:,O:O+H]
    long=pd.DataFrame({"unique_id":np.repeat(ids,730),"ds":np.tile(dates[lo:O],n),"y":Y[:,lo:O].ravel()})
    sf=StatsForecast(models=[CrostonOptimized(alias="CRO"),TSB(alpha_d=0.1,alpha_p=0.1,alias="TSB"),ADIDA(alias="ADIDA")],freq="D",n_jobs=4)
    f=sf.forecast(df=long,h=H)
    L=Y[:,O-364:O]; prof=L.reshape(n,52,7).mean(1); prof=prof/np.maximum(prof.mean(1,keepdims=True),1e-9); P=np.tile(prof,4)
    for a in ["CRO","TSB","ADIDA"]:
        F=f.pivot(index="unique_id",columns="ds",values=a).loc[ids].values
        FC[O][a]=F; FC[O][a+" x weekday"]=F*P
    # reconciliation: scale ensemble items so sum = top-down store forecast (forecast proportions)
    td=FC[O]["Top-down: store regression + ARIMA errors"]; ens=FC[O]["Ensemble (ETS + top-down + LightGBM)"]
    FC[O]["Reconciled ensemble"]=ens*(td.sum(0)/np.maximum(ens.sum(0),1e-9))
    FC[O]["Reconciled TSB x weekday"]=FC[O]["TSB x weekday"]*(td.sum(0)/FC[O]["TSB x weekday"].sum(0))
    out[O]={k:rmse(A,F) for k,F in FC[O].items()}
R=pd.DataFrame(out); R["mean"]=R.mean(1); print(R.sort_values("mean").round(3).to_string())
# per-segment selection: choose on folds 1-3, test on fold 4
cands=["Mean 28d x item weekday","Top-down: store regression + ARIMA errors","ETS per item (additive, m=7)","Global LightGBM","TSB x weekday","CRO x weekday","Ensemble (ETS + top-down + LightGBM)","Reconciled ensemble"]
sel={}
for seg in ["smooth","sparse"]:
    sc={}
    for k in cands:
        e=[]
        for O in ORIG[:3]:
            c=cls_at(O); m=c==seg; e.append(np.mean((Y[m,O:O+H]-FC[O][k][m])**2))
        sc[k]=np.sqrt(np.mean(e))
    sel[seg]=min(sc,key=sc.get); print(seg,{k:round(v,3) for k,v in sorted(sc.items(),key=lambda x:x[1])[:4]})
O=1913; c=cls_at(O); F=np.zeros((n,H))
for seg,k in sel.items(): F[c==seg]=FC[O][k][c==seg]
print("Per-segment selection on fold 4:",sel,"RMSE",round(rmse(Y[:,O:O+H],F),3),"vs ensemble",round(out[O]["Ensemble (ETS + top-down + LightGBM)"],3),"vs reconciled",round(out[O]["Reconciled ensemble"],3))
# probabilistic: on all folds with Reconciled ensemble as mean
rows=[]
for O in ORIG:
    A=Y[:,O:O+H]; M=np.maximum(FC[O]["Reconciled ensemble"],1e-6)
    # NB dispersion per item from last 112 days: var = mu + mu^2/r
    h=Y[:,O-112:O]; mu=h.mean(1); v=h.var(1); r=np.where(v>mu+1e-9,mu**2/np.maximum(v-mu,1e-9),1e6)[:,None]*np.ones((1,H))
    sd=np.maximum(h.std(1),1e-6)[:,None]*np.ones((1,H))
    for q in [0.5,0.8,0.9,0.95]:
        qp=poisson.ppf(q,M); qn=nbinom.ppf(q,r,r/(r+M)); qg=np.maximum(norm.ppf(q,M,sd),0)
        for name,Q in [("Poisson",qp),("Negative binomial",qn),("Normal",qg)]:
            cov=np.mean(A<=Q); qs=np.mean(np.where(A<Q,2*(1-q)*(Q-A),2*q*(A-Q)))
            rows.append(dict(O=O,q=q,dist=name,coverage=cov,qscore=qs,stock=Q.sum()/H))
P=pd.DataFrame(rows).groupby(["q","dist"])[["coverage","qscore","stock"]].mean().round(3); print(P.to_string())
# Winkler 80% (NB vs Normal)
