"""Download T1w scans and metadata of OpenNeuro ds000245 and ds005892 (CC0); verify size and MD5."""
import urllib.request as u,urllib.parse as p,re,os,sys,hashlib
from concurrent.futures import ThreadPoolExecutor as T
B="https://s3.amazonaws.com/openneuro.org/";O=sys.argv[1]
def ls(ds):
    out=[];t=None
    while 1:
        q={"list-type":"2","prefix":ds+"/"}
        if t:q["continuation-token"]=t
        x=u.urlopen(B+"?"+p.urlencode(q),timeout=60).read().decode()
        for c in re.findall(r"<Contents>(.*?)</Contents>",x,re.S):
            out.append((re.search("<Key>(.*?)</Key>",c)[1],int(re.search("<Size>(.*?)</Size>",c)[1]),re.search("<ETag>(.*?)</ETag>",c)[1].replace("&quot;","").strip('"')))
        m=re.search("<NextContinuationToken>(.*?)</Next",x)
        if not m:return out
        t=m[1]
def want(k):return "/derivatives/" not in k and (re.search(r"T1w[^/]*\.nii\.gz$",k) or k.split("/",1)[1] in("participants.tsv","README","dataset_description.json","T1w.json","CHANGES"))
def one(a):
    k,s,e=a;f=os.path.join(O,k);os.makedirs(os.path.dirname(f),exist_ok=True)
    for _ in range(4):
        try:
            if not(os.path.exists(f) and os.path.getsize(f)==s):
                d=u.urlopen(B+p.quote(k),timeout=120).read();open(f,"wb").write(d)
            d=open(f,"rb").read()
            if len(d)==s and("-" in e or hashlib.md5(d).hexdigest()==e):return True
            os.remove(f)
        except Exception as x:err=x
    print("FAILED",k);return False
L=[x for d in(sys.argv[2:] or ("ds000245","ds005892","ds001354")) for x in ls(d) if want(x[0])]
print(len(L),"files",sum(x[1] for x in L)/1e6,"MB",flush=True)
print("ok",sum(T(12).map(one,L)),"of",len(L))
