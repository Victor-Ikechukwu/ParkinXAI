"""Compare candidates by cross-validation on the 75 TRAINING people only (held-back 25 never loaded into a fit)."""
import os,sys,json,warnings
for v in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[v]="1"
sys.argv=["x",".",os.environ["MRI"]];sys.path.insert(0,"training/mri")
import numpy as np;from concurrent.futures import ProcessPoolExecutor
from sklearn.svm import SVC;from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,train_test_split
import train_slices as t;warnings.filterwarnings("ignore");D=sys.argv[2]
def data():
    ids,F,y,s=t.load();tr,te=train_test_split(np.arange(len(y)),test_size=.25,random_state=0,stratify=y*2+s)
    with np.load("training/mri/mri_template.npz") as z:g=z["gm"].astype(float);w=z["wm"].astype(float)
    m=(g+w)[::2,::2,::2]>.2;X={"gm":[],"t1":[]}
    for i in ids:
        f=f"{D}/work/pre/{i}.npz";f=f if os.path.exists(f) else f.replace("/pre/","/excluded/")
        with np.load(f) as z:
            a=z["t1"].astype(np.float32);import SimpleITK as K
            X["gm"].append(z["gm"].astype(np.float32)[::2,::2,::2][m]);X["t1"].append(K.GetArrayFromImage(K.SmoothingRecursiveGaussian(K.GetImageFromArray(a),1.5))[::2,::2,::2][m])
    X={k:np.array(v) for k,v in X.items()};X["net"]=F.mean((1,2))
    return ids,X,y,s,tr,te
def ker(a,b,s,sb,site):
    if site:  # centre each hospital on its own training mean (labels not used)
        a,b=a.copy(),b.copy()
        for k in(0,1):
            mu=a[s==k].mean(0);a[s==k]-=mu;b[sb==k]-=mu
    mu,sd=a.mean(0),a.std(0);ok=sd>1e-4;a=(a[:,ok]-mu[ok])/sd[ok];b=(b[:,ok]-mu[ok])/sd[ok];n=a.shape[1];return a@a.T/n,b@a.T/n
def fp(X,names,site,C,a,b,y,s):
    Ks=[ker(X[n][a],X[n][b],s[a],s[b],site) for n in names];K=sum(k[0] for k in Ks)/len(Ks);Q=sum(k[1] for k in Ks)/len(Ks)
    return SVC(kernel="precomputed",C=C,class_weight="balanced").fit(K,y[a]).decision_function(Q)
CAND=[(n,h) for n in(("gm",),("t1",),("net",),("t1","net"),("gm","t1","net")) for h in(0,1)]
G={}
def init():G["d"]=data()
def job(a):
    c,r=a;ids,X,y,s,tr,te=G["d"];z=np.zeros(len(tr))
    for i,j in StratifiedKFold(5,shuffle=True,random_state=100+r).split(tr,(y*2+s)[tr]):z[j]=fp(X,*CAND[c],1.,tr[i],tr[j],y,s)
    return c,t.site_auc(y[tr],z,s[tr])
if __name__=="__main__":
    with ProcessPoolExecutor(6,initializer=init) as ex:
        R={}
        for c,a in ex.map(job,[(c,r) for c in range(len(CAND)) for r in range(20)],chunksize=5):R.setdefault(c,[]).append(a)
    for c in sorted(R,key=lambda c:-np.mean(R[c])):print(CAND[c],"%.3f ± %.3f"%(np.mean(R[c]),np.std(R[c])))
