import pandas as pd,numpy as np,sys
from scipy.stats import poisson
D,CV=sys.argv[1],sys.argv[2]
tr=pd.read_csv(f"{D}/sales_train_validation_afcs2026.csv").set_index("id"); va=pd.read_csv(f"{D}/sales_test_validation_afcs2025.csv").set_index("id").loc[tr.index]
Y=np.hstack([tr.values,va.values]).astype(float); n=len(Y); first=np.argmax(Y>0,axis=1)
rmse=lambda A,F:np.sqrt(np.mean((A-F)**2))
def flag(O):
    # suspected stock-out: zero run whose probability under Poisson(item mean over prior 112 non-run days) < 1%
    S=np.zeros((n,O),bool)
    for i in range(n):
        y=Y[i,:O]; j=first[i]
        while j<O:
            if y[j]==0:
                k=j
                while k<O and y[k]==0: k+=1
                L=k-j; base=y[max(first[i],j-112):j]; lam=base.mean() if len(base)>=28 else 0
                if lam>0 and np.exp(-lam*L)<0.01 and L>=5: S[i,j:k]=True
                j=k
            else: j+=1
    return S
res={}
for O in [1829,1857,1885,1913]:
    S=flag(O); A=Y[:,O:O+28]
    cur=S[:,O-1]; 
    L=Y[:,O-364:O]; prof=L.reshape(n,52,7).mean(1); prof=prof/np.maximum(prof.mean(1,keepdims=True),1e-9); P=np.tile(prof,4)
    y28=Y[:,O-28:O].copy(); y28[S[:,O-28:O]]=np.nan
    m_in=np.nanmean(np.where(np.isnan(y28).all(1,keepdims=True),np.nan,y28),1)
    # fallback for fully out-of-stock window: mean over last 112 in-stock days
    y112=Y[:,O-112:O].copy(); y112[S[:,O-112:O]]=np.nan; m112=np.nanmean(y112,1)
    m_in=np.where(np.isnan(m_in),m112,m_in); m_in=np.nan_to_num(m_in)
    base=Y[:,O-28:O].mean(1,keepdims=True)*P; adj=m_in[:,None]*P
    fc=np.load(f"{CV}/fc_{O}.npy",allow_pickle=True).item()
    res[O]=dict(stockout_items_at_origin=int(cur.sum()), share_days_flagged=S[:,O-365:O].mean().round(4), base=rmse(A,base), instock=rmse(A,adj), jump_from_flagged=None)
    if O==1913:
        d_tr=Y[:,1885:1913].mean(1); d_va=A.mean(1); j=d_va-d_tr
        anyS=S[:,1885:1913].any(1)
        print("items with suspected stock-out in last 4 train weeks:",int(anyS.sum()),"share of validation jump from them:",round(j[anyS].sum()/j.sum(),2))
        np.save(f"{CV}/stockflag_1913.npy",S)
pd.set_option("display.width",200); print(pd.DataFrame(res).T[["stockout_items_at_origin","share_days_flagged","base","instock"]].to_string())
