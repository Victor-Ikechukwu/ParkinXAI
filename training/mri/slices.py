"""usage: slices.py APP_DIR DATA_DIR  -> DATA_DIR/work/slices.npz (pictures and MobileNet features)"""
import sys, glob, os
sys.path.insert(0, sys.argv[1])
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D = sys.argv[2]
def one(f):
    import pd_core as c
    global N
    try: N
    except NameError: N = c.DrawingModel()
    i = f.replace("\\", "/").split("/")[-3]
    try:
        p = [c.prepare_slice(s) for s in c.read_nifti(open(f, "rb").read())]
        F = [[N.feature_maps(q).mean((1, 2)) for q in (x, x[:, ::-1].copy())] for x in p]
        return ("A_" if "ds000245" in f else "C_" if "ds001354" in f else "B_") + i, np.array(p)[..., 0], np.array(F, np.float32)
    except Exception as e: return i, repr(e), None
if __name__ == "__main__":
    fs = sorted(glob.glob(D + "/ds*/**/*T1w*.nii.gz", recursive=True))
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(one, fs))
    for r in R:
        if r[2] is None: print("FAILED", *r[:2])
    R = [r for r in R if r[2] is not None]
    np.savez_compressed(D + "/work/slices.npz", ids=[r[0] for r in R], pics=[r[1] for r in R], feats=[r[2] for r in R]); print(len(R), "scans")
    from PIL import Image
    S = np.zeros((10 * 114, 20 * 114), np.uint8)
    for k, r in enumerate(R[:100]):
        for j, q in enumerate((r[1][1], r[1][5])): S[k // 10 * 114:k // 10 * 114 + 112, (k % 10 * 2 + j) * 114:(k % 10 * 2 + j) * 114 + 112] = q[::2, ::2]
    Image.fromarray(S).save(D + "/work/slices.png")
