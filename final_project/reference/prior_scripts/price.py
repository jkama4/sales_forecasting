import pandas as pd,numpy as np,sys,warnings; warnings.filterwarnings("ignore")
D=sys.argv[1]
tr=pd.read_csv(f"{D}/sales_train_validation_afcs2026.csv").set_index("id"); va=pd.read_csv(f"{D}/sales_test_validation_afcs2025.csv").set_index("id").loc[tr.index]
Y=np.hstack([tr.values,va.values]).astype(float); n=len(Y)
items=tr.index.str.replace("_TX_3_validation","")
cal=pd.read_csv(f"{D}/calendar_afcs2026.csv"); wk=cal.wm_yr_wk.values
pr=pd.read_csv(f"{D}/sell_prices_afcs2026.csv")
print("price rows",len(pr),"items",pr.item_id.nunique(),"stores",pr.store_id.unique(),"weeks",pr.wm_yr_wk.min(),pr.wm_yr_wk.max(),"cal last wk",wk[-1])
P=pr.pivot(index="item_id",columns="wm_yr_wk",values="sell_price").reindex(items)
Pd=P.reindex(columns=wk).values  # item x day (1969)
print("items with price at d_1969:",np.isfinite(Pd[:,-1]).mean().round(3),"missing price but sales>0 days:",int(((~np.isfinite(Pd[:,:1941]))&(Y>0)).sum()))
ref=np.nanmedian(Pd[:,:1913],axis=1)[:,None]; rel=Pd/ref
chg=np.nanmean(np.abs(np.diff(Pd[:,:1913],axis=1))>1e-9,axis=1)
print("share of item-weeks with price change (train):",round(float(np.nanmean(np.abs(np.diff(P.values[:, :],axis=1))>1e-9)),3))
# jump explanation
d_tr=Y[:,1885:1913].mean(1); d_va=Y[:,1913:1941].mean(1); jump=d_va-d_tr
p_tr=np.nanmean(Pd[:,1885:1913],1); p_va=np.nanmean(Pd[:,1913:1941],1); dp=100*(p_va/p_tr-1)
top=np.argsort(-jump)[:20]
print("top20 jump items: median price change %",np.nanmedian(dp[top]).round(1),"n with price cut>=5%:",int((dp[top]<=-5).sum()),"| all items median",np.nanmedian(dp).round(1),"n cut>=5%",int((dp<=-5).sum()))
cut=dp<=-5; print("items with >=5% cut: n",int(cut.sum()),"sales change %",round(100*(d_va[cut].sum()/d_tr[cut].sum()-1),1),"| others",round(100*(d_va[~cut].sum()/d_tr[~cut].sum()-1),1), "| share of total jump from cut items",round(jump[cut].sum()/jump.sum(),2))
for i in top[:8]: print(items[i],round(d_tr[i],1),"->",round(d_va[i],1),"price",round(p_tr[i],2),"->",round(p_va[i],2))
# elasticity: weekly, items mean>=0.5/day, log(sales+1) on log(rel price) with item and week fixed effects
weeks=pd.Series(wk[:1913]); W=pd.DataFrame(Y[:,:1913]).T.groupby(weeks.values).sum().T.values  # items x weeks
wl=np.unique(wk[:1913]); RP=P.reindex(columns=wl).values/ref
ok=np.isfinite(RP)&(np.arange(len(wl))[None,:]>=0)
rows=[]
for i in range(n):
    for j in range(len(wl)):
        if np.isfinite(RP[i,j]) and W[i,j]>=0: rows.append((i,j,np.log1p(W[i,j]),np.log(RP[i,j])))
df=pd.DataFrame(rows,columns=["i","j","ly","lp"]); df=df[df.groupby("i").ly.transform("mean")>np.log1p(3.5)]
# two-way demeaning (approx: iterate)
for c in ["ly","lp"]:
    x=df[c].copy()
    for _ in range(10): x=x-x.groupby(df.i).transform("mean"); x=x-x.groupby(df.j).transform("mean")
    df[c+"_d"]=x
b=(df.lp_d*df.ly_d).sum()/(df.lp_d**2).sum(); print("pooled elasticity (item+week FE):",round(b,2),"items used",df.i.nunique())
el=[]
for i,g in df.groupby("i"):
    if g.lp_d.std()>0.02: el.append((g.lp_d*g.ly_d).sum()/(g.lp_d**2).sum())
el=np.array(el); print("per-item elasticities: n",len(el),"median",np.median(el).round(2),"share negative",np.mean(el<0).round(2),"IQR",np.percentile(el,[25,75]).round(2))
np.save("/tmp/afcs/cv/relprice.npy",rel); print("beta saved")
