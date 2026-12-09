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
sp=pd.read_csv(f"{D}/sell_prices_afcs2026.csv"); sp["iid"]=sp.item_id
wk=cal.wm_yr_wk.values; it=tr.index.str.replace("_TX_3_validation","").values
pw=sp.pivot_table(index="item_id",columns="wm_yr_wk",values="sell_price").reindex(it)
PR=pw.reindex(columns=wk).values.astype(float)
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
    P=PR[:,:O+H]; med=np.nanmedian(np.where(np.arange(O+H)<O,P,np.nan),1,keepdims=True)
    pr=pd.DataFrame({"item":np.repeat(np.arange(n),O+H),"d":np.tile(np.arange(1,O+H+1),n),"price":P.ravel(),"relp":(P/med).ravel()})
    pr["pchg7"]=pr.groupby("item").price.pct_change(7); pr["prmax"]=pr.price/pr.groupby("item").price.transform(lambda x:x.rolling(91,min_periods=1).max())
    df=df.merge(pr,on=["item","d"],how="left")
    feats=[x for x in df.columns if x not in ("y","d","first")]
    trn=df[(df.d>O-730)&(df.d<=O)]; tst=df[df.d>O]
    m=lgb.LGBMRegressor(objective="tweedie",tweedie_variance_power=1.1,n_estimators=600,learning_rate=0.03,num_leaves=63,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
    m.fit(trn[feats],trn.y,categorical_feature=["item"])
    F=np.zeros((n,H)); p=m.predict(tst[feats])
    F[tst.item.values,tst.d.values-O-1]=p
    return F,pd.Series(m.feature_importances_,feats)

res=[]
for O in ORIG:
    F,imp=lgb_fc(O); A=Y[:,O:O+H]; r=metrics(A,F,O); r["origin"]=O; res.append(r); print(O,round(r["RMSE"],3),flush=True)
    np.save(f"{OUT}/lgbprice_{O}.npy",F); imp.to_csv(f"{OUT}/lgbprice_imp_{O}.csv")
print(pd.DataFrame(res).set_index("origin")[["RMSE","MAE","Total RMSE","Bias %"]].to_string())
