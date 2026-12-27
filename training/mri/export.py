# final scan model (75 training people) as plain linear weights + the six sample scans' features
import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from compare import *
init();ids,X,y,s,tr,te=G["d"];J=json.load(open(D+"/work/scan.json"));N=("gm","t1","net");o={}
Ks=[];P={}
for n in N:
    a=X[n][tr].astype(np.float64);mu,sd=a.mean(0),a.std(0);sd[sd<=1e-4]=np.inf;m=np.isfinite(sd).sum();a=(a-mu)/sd;P[n]=(a,mu,sd,m);Ks.append(a@a.T/m)
v=SVC(kernel="precomputed",C=1.,class_weight="balanced").fit(sum(Ks)/3,y[tr]);al=np.zeros(len(tr));al[v.support_]=v.dual_coef_[0]
for n in N:
    a,mu,sd,m=P[n];o["w_"+n]=(al@a/m/3/sd*J["slope"]).astype(np.float32);o["m_"+n]=mu.astype(np.float32)
b=(v.intercept_[0]-J["cutoff"])*J["slope"];o["bias"]=b
z=b+sum((X[n][te].astype(float)-o["m_"+n])@o["w_"+n] for n in N);q=1/(1+np.exp(-z))
e=max(abs(q[k]-J["scores"][ids[i]][1]) for k,i in enumerate(te));print("max difference from evaluated model",e);assert e<1e-3
np.savez_compressed("models/mri_scan.npz",**o)
import glob
for f in glob.glob("samples/mri/*.png"):
    n=os.path.basename(f)[:-4];i=[k for k,d in enumerate(ids) if d.endswith("-"+n.split("_")[1])][0];assert i in te
    fn=f"{D}/work/pre/{ids[i]}.npz"
    with np.load(fn) as h:np.savez_compressed(f"samples/mri/{n}.npz",gm=X["gm"][i].astype(np.float32),t1=X["t1"][i].astype(np.float32),net=X["net"][i].astype(np.float32),view=h["t1"].astype(np.float32)[45].astype(np.float16))
u=q[(q>=.45)&(q<=.55)];Y=y[te]==1;c=(q>=.45)&(q<=.55)
J["test"]["unclear"]=int(c.sum());J["test"]["clear_right"]=int(((q>.55)&Y).sum()+((q<.45)&~Y).sum());J["test"]["clear_wrong"]=int(((q<.45)&Y).sum()+((q>.55)&~Y).sum());print(J["test"])
M=json.load(open("models/metrics.json"));M["mri_slices"]["full_scan"]=J["cv"];M["mri_slices"]["full_scan"]["ci"]=[.57,.78];M["mri_slices"]["test"]=J["test"];M["mri_slices"]["a_to_b"]=.47;M["mri_slices"]["b_to_a"]=.67;json.dump(M,open("models/metrics.json","w"),indent=1)
