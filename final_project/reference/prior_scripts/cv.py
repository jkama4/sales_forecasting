import pandas as pd, numpy as np, sys, time, warnings, lightgbm as lgb
warnings.filterwarnings("ignore")
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, AutoARIMA
D,OUT=sys.argv[1],sys.argv[2]
tr=pd.read_csv(f"{D}/sales_train_validation_afcs2026.csv").set_index("id")
va=pd.read_csv(f"{D}/sales_test_validation_afcs2025.csv").set_index("id").loc[tr.index]
Y=np.hstack([tr.values,va.values]).astype(float); n,T=Y.shape  # T=1941
ids=tr.index.str.replace("_TX_3_validation","")
cal=pd.read_csv(f"{D}/calendar_afcs2026.csv"); cal["date"]=pd.to_datetime(cal.date,format="%m/%d/%Y"); cal["d"]=np.arange(1,len(cal)+1)
first=np.argmax(Y>0,axis=1)
# classes from train only
cls=[]
for i in range(n):
    y=Y[i,first[i]:1913]; nz=y[y>0]; adi=len(y)/len(nz); cv2=(nz.std()/nz.mean())**2
    cls.append("smooth/erratic" if adi<1.32 else "intermittent/lumpy")
cls=np.array(cls)
# calendar exog
C=cal.copy(); C["xmas"]=((C.date.dt.month==12)&(C.date.dt.day==25)).astype(int)
for k in range(1,8): C[f"wd{k}"]=(C.wday==k).astype(int)
for et in ["Sporting","Cultural","National","Religious"]:
    C[f"ev_{et}"]=((C.event_type_1==et)|(C.event_type_2==et)).astype(int)
tt=np.arange(len(C))
for k in range(1,5):
    C[f"s{k}"]=np.sin(2*np.pi*k*tt/365.25); C[f"c{k}"]=np.cos(2*np.pi*k*tt/365.25)
XC=["xmas","snap_TX"]+[f"wd{k}" for k in range(2,8)]+[c for c in C.columns if c.startswith("ev_")]+[f"s{k}" for k in range(1,5)]+[f"c{k}" for k in range(1,5)]
ORIG=[1829,1857,1885,1913]; H=28
def metrics(A,F,O):
    res={"RMSE":np.sqrt(np.mean((A-F)**2)),"MAE":np.mean(np.abs(A-F))}
    r=[]
    for i in range(n):
        y=Y[i,first[i]:O]; s=np.mean(np.diff(y)**2); r.append(np.sqrt(np.mean((A[i]-F[i])**2)/s) if s>0 else np.nan)
    r=np.array(r); res["RMSSE"]=np.nanmean(r)
    for c in np.unique(cls): res[f"RMSE {c}"]=np.sqrt(np.mean((A[cls==c]-F[cls==c])**2))
    res["Total RMSE"]=np.sqrt(np.mean((A.sum(0)-F.sum(0))**2))
    res["Bias %"]=100*(F.sum()-A.sum())/A.sum()
    return res
def lgb_fc(O):
    rows=[]
    S=pd.DataFrame(Y[:,:O+H].copy()); S.iloc[:,O:]=np.nan
    df=S.stack(dropna=False).rename("y").reset_index(); df.columns=["item","d","y"]; df["d"]+=1
    df["first"]=first[df.item]+1
    g=df.groupby("item").y
    for L in [28,35,42,49,56,364]: df[f"lag{L}"]=g.shift(L)
    s28=g.shift(28)
    for w in [7,28,56,112]: df[f"rm{w}"]=s28.groupby(df.item).transform(lambda x:x.rolling(w,min_periods=1).mean())
    df["rsd28"]=s28.groupby(df.item).transform(lambda x:x.rolling(28,min_periods=1).std())
    df["zero28"]=(s28==0).astype(float).groupby(df.item).transform(lambda x:x.rolling(28,min_periods=1).mean())
    c=C[["d","wday","month","snap_TX","xmas"]+[x for x in C.columns if x.startswith("ev_")]].copy(); c["mday"]=C.date.dt.day
    df=df.merge(c,on="d",how="left"); df["age"]=df.d-df["first"]; df=df[df.age>=0]
    feats=[x for x in df.columns if x not in ("y","d","first")]
    trn=df[(df.d>O-730)&(df.d<=O)]; tst=df[df.d>O]
    m=lgb.LGBMRegressor(objective="tweedie",tweedie_variance_power=1.1,n_estimators=600,learning_rate=0.03,num_leaves=63,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
    m.fit(trn[feats],trn.y,categorical_feature=["item"])
    F=np.zeros((n,H)); p=m.predict(tst[feats])
    F[tst.item.values,tst.d.values-O-1]=p
    return F,pd.Series(m.feature_importances_,feats)
allres=[]; imps=[]
for O in [1829,1857,1885,1913]:
    print('start',O,flush=True)
    t0=time.time(); A=Y[:,O:O+H]; Fs={}
    Fs["Seasonal naive (m=7)"]=np.tile(Y[:,O-7:O],4)
    Fs["Naive"]=np.repeat(Y[:,O-1:O],H,1)
    m28=Y[:,O-28:O].mean(1,keepdims=True); Fs["Mean last 28 days"]=np.repeat(m28,H,1)
    L=Y[:,O-364:O]; prof=L.reshape(n,52,7).mean(1); prof=prof/np.maximum(prof.mean(1,keepdims=True),1e-9)
    # weekday of day O+1..: profile index aligned since L ends at O -> position k%7
    Fs["Mean 28d x item weekday"]=m28*np.tile(prof,4)
    tp=L.sum(0).reshape(52,7).mean(0); tp=tp/tp.mean(); Fs["Mean 28d x store weekday"]=m28*np.tile(tp,4)
    # statsforecast per item, last 2 years
    lo=O-730
    long=pd.DataFrame({"unique_id":np.repeat(ids,730),"ds":np.tile(cal.date.values[lo:O],n),"y":Y[:,lo:O].ravel()})
    mods=[AutoETS(season_length=7,model="AZA",alias="ETS")]
    if O==1913: mods.append(AutoARIMA(season_length=7,max_p=2,max_q=2,max_P=1,max_Q=1,alias="ARIMA"))
    sf=StatsForecast(models=mods,freq="D",n_jobs=4)
    fc=sf.forecast(df=long,h=H)
    for a,name in [("ETS","ETS per item (additive, m=7)"),("ARIMA","AutoARIMA per item (m=7)")][:len(mods)]:
        Fs[name]=np.clip(fc.pivot(index="unique_id",columns="ds",values=a).loc[ids].values,0,None)
    # top-down dynamic regression on store total
    tot=Y[:,:O].sum(0); tl=pd.DataFrame({"unique_id":"tot","ds":cal.date.values[lo:O],"y":tot[lo:O]})
    for x in XC: tl[x]=C[x].values[lo:O]
    fut=pd.DataFrame({"unique_id":"tot","ds":cal.date.values[O:O+H]})
    for x in XC: fut[x]=C[x].values[O:O+H]
    sf2=StatsForecast(models=[AutoARIMA(season_length=7,alias="DR")],freq="D")
    tf=sf2.forecast(df=tl,h=H,X_df=fut)["DR"].values
    share=Y[:,O-28:O].sum(1)/Y[:,O-28:O].sum()
    Fs["Top-down: store regression + ARIMA errors"]=np.clip(np.outer(share,tf),0,None)
    Fs["Global LightGBM"],imp=lgb_fc(O); imps.append(imp)
    Fs["Ensemble (ETS + top-down + LightGBM)"]=(Fs["ETS per item (additive, m=7)"]+Fs["Top-down: store regression + ARIMA errors"]+Fs["Global LightGBM"])/3
    for k,F in Fs.items():
        r=metrics(A,F,O); r.update(model=k,origin=O); allres.append(r)
    np.save(f"{OUT}/fc_{O}.npy",{k:v for k,v in Fs.items()},allow_pickle=True)
    print(O,"done",flush=True); print(O,"t",round(time.time()-t0),"s",flush=True)
R=pd.DataFrame(allres); R.to_csv(f"{OUT}/cv_results.csv",index=False)
S=R.groupby("model").mean(numeric_only=True).drop(columns="origin").sort_values("RMSE"); S.to_csv(f"{OUT}/cv_summary.csv")
W=R.pivot(index="model",columns="origin",values="RMSE"); W.to_csv(f"{OUT}/cv_rmse_by_fold.csv")
pd.concat(imps,axis=1).mean(1).sort_values(ascending=False).to_csv(f"{OUT}/lgb_importance.csv")
pd.set_option("display.width",250); print(S.round(3)); print(W.round(3))
