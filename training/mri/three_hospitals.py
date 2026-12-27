"""Three hospitals: same recipe with and without the new people, on identical folds."""
import os,sys,json,csv,warnings
for v in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[v]="1"
import numpy as np;from concurrent.futures import ProcessPoolExecutor
from sklearn.svm import SVC;from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold,train_test_split
warnings.filterwarnings("ignore");D=os.environ["MRI"];N=("gm","t1","net");G={}
def data():
    import SimpleITK as K
    a,b=np.load(D+"/work/slices_100.npz"),np.load(D+"/work/slices_new.npz");ids=np.r_[a["ids"],b["ids"]];F=np.concatenate([a["feats"],b["feats"]]).astype(float);Y={}
    for k,ds in(("A","ds000245"),("B","ds005892"),("C","ds001354")):
        for r in csv.DictReader(open(f"{D}/{ds}/participants.tsv",encoding="utf-8-sig"),delimiter="\t"):
            i=r["participant_id"];Y[k+"_"+i]=int(i[4:7]!="CTL" if k=="A" else r["group"].lower()!="control")
    y=np.array([Y[i] for i in ids]);s=np.array(["ABC".index(i[0]) for i in ids])
    with np.load("models/mri_template.npz") as z:m=(z["gm"].astype(float)+z["wm"].astype(float))[::2,::2,::2]>.2
    X={"gm":[],"t1":[]}
    for i in ids:
        f=f"{D}/work/pre/{i}.npz";f=f if os.path.exists(f) else f.replace("/pre/","/excluded/")
        with np.load(f) as z:
            X["gm"].append(z["gm"].astype(np.float32)[::2,::2,::2][m]);X["t1"].append(K.GetArrayFromImage(K.SmoothingRecursiveGaussian(K.GetImageFromArray(z["t1"].astype(np.float32)),1.5))[::2,::2,::2][m])
    X={k:np.array(v) for k,v in X.items()};X["net"]=F.mean((1,2))
    old=np.flatnonzero(s<2);new=np.flatnonzero(s==2)
    tr,te=train_test_split(old,test_size=.25,random_state=0,stratify=(y*2+s)[old]);t2,e2=train_test_split(new,test_size=.25,random_state=0,stratify=y[new])
    return ids,X,y,s,np.r_[tr,t2],np.r_[te,e2],F
def fp(X,a,b,y):
    K=Q=0
    for n in N:
        u,v=X[n][a],X[n][b];mu,sd=u.mean(0),u.std(0);ok=sd>1e-4;u=(u[:,ok]-mu[ok])/sd[ok];v=(v[:,ok]-mu[ok])/sd[ok];K=K+u@u.T/ok.sum()/3;Q=Q+v@u.T/ok.sum()/3
    return SVC(kernel="precomputed",C=1.,class_weight="balanced").fit(K,y[a]).decision_function(Q)
def cutoff(X,i0,y,s,seeds):
    q=[];g=(y*3+s)[i0]
    for r in seeds:
        z=np.zeros(len(i0))
        for i,j in StratifiedKFold(5,shuffle=True,random_state=500+r).split(i0,g):z[j]=fp(X,i0[i],i0[j],y)
        q.append(z)
    q=np.concatenate(q);l=np.tile(y[i0],len(seeds));c=np.sort(q);c=(c[1:]+c[:-1])/2
    k=c[int(np.argmin([abs((q[l==1]>k).mean()-(q[l==0]<=k).mean()) for k in c]))]
    return k,LogisticRegression(C=1e3,class_weight="balanced").fit((q-k)[:,None],l).coef_[0,0]
def init():G["d"]=data()
def job(r):
    ids,X,y,s,*_=G["d"];z=np.zeros((2,len(y)))
    for i,j in StratifiedKFold(5,shuffle=True,random_state=r).split(y,y*3+s):
        for m,a in enumerate((i[s[i]<2],i)):z[m,j]=fp(X,a,j,y)-cutoff(X,a,y,s,range(2))[0]
    return z
def sa(y,z,s,S):return np.mean([auc(y[s==k],z[s==k]) for k in S])
if __name__=="__main__":
    init();ids,X,y,s,tr,te,F=G["d"];print(len(y),"people; train",len(tr),"held back",len(te))
    with ProcessPoolExecutor(7,initializer=init) as ex:Z=np.array(list(ex.map(job,range(14))))
    np.save(D+"/work/three_cv.npy",Z)
    for m,n in enumerate(("without new people","with new people")):
        q=Z[:,m];print(n,"| AUC first two hospitals %.3f | all three %.3f | each"%(np.mean([sa(y,v,s,(0,1)) for v in q]),np.mean([sa(y,v,s,(0,1,2)) for v in q])),[round(float(np.mean([sa(y,v,s,(k,)) for v in q])),2) for k in(0,1,2)],"sens %.2f spec %.2f"%((q[:,y==1]>0).mean(),(q[:,y==0]<=0).mean()))
    for k in(0,1,2):
        a,b=np.flatnonzero(s!=k),np.flatnonzero(s==k);print("hospital",'ABC'[k],"left out: AUC %.2f"%auc(y[b],fp(X,a,b,y)))
