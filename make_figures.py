"""Makes the figures used in the report."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from freight import Context, make_features, FreightModel
C="#064A56"; A="#E07A5F"
tr=pd.read_csv("data/train_test.csv",parse_dates=["date"]); va=pd.read_csv("data/validation.csv",parse_dates=["date"])
ctx=Context(tr,va); F=make_features(tr,ctx); F["y"]=np.log(F.posted_rate)
# figure 1: timeline
fig,ax=plt.subplots(figsize=(9,3.2),dpi=160)
m=F.groupby("date").apply(lambda g:(g.posted_rate/g.distance).median())
ax.plot(m.index,m.values,color=C,lw=1.6,label="median dollars per mile (train)")
ax.axvspan(pd.Timestamp("2025-01-01"),pd.Timestamp("2025-10-31"),color=C,alpha=.05)
ax.axvspan(pd.Timestamp("2025-11-01"),pd.Timestamp("2025-12-31"),color=A,alpha=.15)
ax.text(pd.Timestamp("2025-11-03"),m.max()*.995,"validation set\n(Nov to Dec, unlabeled)",fontsize=8,va="top",color="#8a3b25")
ax2=ax.twinx(); d=ctx.daily.mi_day.sort_index(); ax2.plot(d.index,d.values,color="#888",lw=1,ls="--"); ax2.set_ylabel("market index (daily average)",fontsize=8)
ax.set_ylabel("dollars per mile",fontsize=9); ax.set_title("Train is Jan to Oct, validation is Nov to Dec (out of time)",loc="left",fontsize=10,fontweight="bold")
ax.spines[["top"]].set_visible(False); ax2.spines[["top"]].set_visible(False); fig.tight_layout(); fig.savefig("outputs/fig_timeline.png"); plt.close()
# figure 2: wrong rates
from sklearn.linear_model import Ridge
from freight import LINEAR
res=F.y-Ridge(1e-3).fit(F[LINEAR],F.y).predict(F[LINEAR])
fig,ax=plt.subplots(1,2,figsize=(9,3),dpi=160)
ax[0].hist(res.clip(-2,2),bins=120,color=C); ax[0].set_yscale("log"); ax[0].set_title("Error of a simple first fit",fontsize=9,loc="left",fontweight="bold"); ax[0].set_xlabel("error in log rate (clipped)",fontsize=8)
mad=1.4826*np.median(np.abs(res-np.median(res))); keep=np.abs(res-np.median(res))<6*mad
ax[1].scatter(F.distance[keep],F.posted_rate[keep],s=1,color=C,alpha=.25,label="kept"); ax[1].scatter(F.distance[~keep],F.posted_rate[~keep],s=3,color=A,label=f"dropped ({(~keep).sum()})")
ax[1].set_xlabel("distance (mi)",fontsize=8); ax[1].set_ylabel("posted rate (dollars)",fontsize=8); ax[1].legend(fontsize=7,markerscale=4); ax[1].set_title("1.4% wrong rates",fontsize=9,loc="left",fontweight="bold")
for a in ax: a.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig("outputs/fig_outliers.png"); plt.close()
# figure 3: last test, actual and predicted
T=F[F.date<="2025-08-31"]; V=F[F.date>"2025-08-31"]; mod=FreightModel().fit(T,T.y.values); p=mod.predict_log(V); ok=np.abs(V.y-p)<.5
fig,ax=plt.subplots(figsize=(4.6,4),dpi=160)
ax.scatter(np.exp(V.y[ok]),np.exp(p[ok]),s=1.5,color=C,alpha=.3); lim=[0,np.exp(V.y[ok]).max()]; ax.plot(lim,lim,color=A,lw=1)
ax.set_xlabel("actual rate (dollars)",fontsize=8); ax.set_ylabel("predicted rate (dollars)",fontsize=8); ax.set_title("Hold-out Sep to Oct (trained Jan to Aug)",fontsize=9,loc="left",fontweight="bold"); ax.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig("outputs/fig_holdout.png"); plt.close()
print("ok",(~keep).sum())
