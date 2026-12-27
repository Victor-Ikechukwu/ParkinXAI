"""Current app scan model, unchanged, on the 28 people from the new hospital."""
import sys,os,glob;sys.path.insert(0,".")
import numpy as np,pd_core as c,SimpleITK as K
from sklearn.metrics import roc_auc_score as auc
W=sys.argv[1];m=c.ScanModel();z=np.load(W+"/slices_new.npz");q=[];y=[];pic=[]
for i,F in zip(z["ids"],z["feats"]):
    with np.load(f"{W}/pre/{i}.npz") as h:
        t=K.GetArrayFromImage(K.SmoothingRecursiveGaussian(K.GetImageFromArray(h["t1"].astype(np.float32)),1.5))
        f=dict(gm=h["gm"].astype(np.float32)[::2,::2,::2][m.mask],t1=t[::2,::2,::2][m.mask],net=F.mean((0,1)),view=h["t1"][45].astype(np.float32))
    q.append(m.predict_features(f).probability);y.append(int("pddn" in i));h=m.slices.h;pic.append(c._sigmoid(h["weight"]@F[3,0]+h["bias"]))
q,y,pic=map(np.array,(q,y,pic));g=np.random.default_rng(0)
for n,p in(("scan",q),("picture",pic)):
    B=[]
    for _ in range(2000):
        k=np.r_[g.choice(np.flatnonzero(y==0),14),g.choice(np.flatnonzero(y==1),14)];B.append(auc(y[k],p[k]))
    print(n,"AUC %.2f"%auc(y,p),np.percentile(B,[2.5,97.5]).round(2),"found",((p>=.5)&(y==1)).sum(),"/14 cleared",((p<.5)&(y==0)).sum(),"/14","range %.2f-%.2f"%(p.min(),p.max()))
