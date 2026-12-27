import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from compare import *
from sklearn.metrics import roc_auc_score as auc
N=("gm","t1","net")
def inner(X,i0,y,s,seeds):
    """Out-of-fold scores on training people -> cut-off (sensitivity = specificity) and score-to-probability slope."""
    Z=[]
    for r in seeds:
        z=np.zeros(len(i0))
        for i,j in StratifiedKFold(5,shuffle=True,random_state=500+r).split(i0,(y*2+s)[i0]):z[j]=fp(X,N,0,1.,i0[i],i0[j],y,s)
        Z.append(z)
    q=np.concatenate(Z);l=np.tile(y[i0],len(Z));c=np.sort(q);c=(c[1:]+c[:-1])/2
    d=[abs((q[l==1]>k).mean()-(q[l==0]<=k).mean()) for k in c];k=c[int(np.argmin(d))]
    a=LogisticRegression(C=1e3,class_weight="balanced").fit((q-k)[:,None],l).coef_[0,0]
    return k,a
def cvk(r):
    ids,X,y,s,tr,te=G["d"];z=np.zeros(len(y))
    for i,j in StratifiedKFold(5,shuffle=True,random_state=r).split(y,y*2+s):
        k,_=inner(X,i,y,s,range(3));z[j]=fp(X,N,0,1.,i,j,y,s)-k
    return z
if __name__=="__main__":
    init();ids,X,y,s,tr,te=G["d"];k,a=inner(X,tr,y,s,range(10));z=fp(X,N,0,1.,tr,te,y,s)-k;Y=y[te]==1;p=z>0
    print("cutoff",k,"slope",a);print("held-back found %d/%d cleared %d/%d"%((p&Y).sum(),Y.sum(),(~p&~Y).sum(),(~Y).sum()))
    with ProcessPoolExecutor(6,initializer=init) as ex:Z=np.array(list(ex.map(cvk,range(12))))
    se,sp=(Z[:,y==1]>0).mean(1),(Z[:,y==0]<=0).mean(1);A=[t.site_auc(y,q,s) for q in Z]
    o=dict(auc_mean=np.mean(A),auc_sd=np.std(A),sensitivity_mean=se.mean(),sensitivity_sd=se.std(),specificity_mean=sp.mean(),specificity_sd=sp.std());print(o)
    json.dump(dict(cutoff=k,slope=a,cv=o,test=dict(people=25,healthy=int((~Y).sum()),parkinsons=int(Y.sum()),tp=int((p&Y).sum()),fn=int((~p&Y).sum()),tn=int((~p&~Y).sum()),fp=int((p&~Y).sum()),auc=auc(y[te],z)),scores={ids[i]:[int(y[i]),float(1/(1+np.exp(-a*v)))] for i,v in zip(te,z)}),open(D+"/work/scan.json","w"),indent=1)
    H="CTL01 MJF040 MJF072 MJF019 MJF035 ODP15".split()
    for i,v in zip(te,z):
        if ids[i][6:] in H:print(ids[i],"%.2f"%(1/(1+np.exp(-a*v))))
