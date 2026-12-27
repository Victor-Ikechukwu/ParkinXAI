import sys,time,glob,os,re
sys.path.insert(0,sys.argv[1]);D=sys.argv[2]
import numpy as np,SimpleITK as s,mri_core as c
def run(f):
    T=c.load_template(sys.argv[1]+"/mri_template.npz");t=time.time()
    n=f.replace("\\","/").split("/");i=n[-4 if n[-3].startswith("ses") else -3];o=f"{D}/work/pre/{('A' if 'ds000245' in f else 'C' if 'ds001354' in f else 'B')}_{i}.npz"
    if os.path.exists(o):return i,"cached"
    try:
        r=c.preprocess(s.ReadImage(f),T);np.savez_compressed(o,**{k:(v.astype(np.float16) if getattr(v,"ndim",0)==3 else v) for k,v in r.items()});return i,round(r["fit"],3),r["mu"].round(2).tolist(),round(time.time()-t)
    except Exception as e:return i,"ERR "+repr(e)[:200]
if __name__=="__main__":
    from multiprocessing import Pool
    os.makedirs(D+"/work/pre",exist_ok=True)
    F=sorted(glob.glob(D+"/ds*/**/*T1w*.nii.gz",recursive=True))
    if len(sys.argv)>3:F=[F[int(k)] for k in sys.argv[3].split(",")]
    with Pool(5) as p:
        for x in p.imap_unordered(run,F):print(*x,flush=True)
