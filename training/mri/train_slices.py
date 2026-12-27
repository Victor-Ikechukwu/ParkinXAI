"""Train and test the experimental slice model. usage: train_slices.py APP_DIR DATA_DIR
The 75/25 split and the sample pictures use one fixed seed. People never appear on both sides."""
import csv, json, os, sys, warnings
from concurrent.futures import ProcessPoolExecutor
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
warnings.filterwarnings("ignore")
APP, D = sys.argv[1:3]
CS = 10.0 ** np.arange(-5, 0)

def load():
    z = np.load(D + "/work/slices.npz"); ids = z["ids"]; Y = {}
    for k, ds in (("A", "ds000245"), ("B", "ds005892")):
        for r in csv.DictReader(open(f"{D}/{ds}/participants.tsv", encoding="utf-8-sig"), delimiter="\t"):
            i = r["participant_id"]; Y[k + "_" + i] = int(i[4:7] != "CTL" if k == "A" else r["group"] != "Control")
    return ids, z["feats"].astype(float), np.array([Y[i] for i in ids]), np.array([int(i[0] == "B") for i in ids])

def fit(F, y, C):
    """F: people x slices x flips x 1280. Returns weight and bias on raw features."""
    X = F.mean(2).reshape(-1, F.shape[-1]); t = np.repeat(y, F.shape[1]); mu, sd = X.mean(0), X.std(0) + 1e-3
    A = (X - mu) / sd; w, V = np.linalg.eigh(A @ A.T); k = w > 1e-8 * w.max(); R = A.T @ V[:, k] / np.sqrt(w[k])
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=300).fit(A @ R, t)
    b = R @ m.coef_[0] / sd
    return b, float(m.intercept_[0] - b @ mu)

def score(F, m): return F[:, :, 0] @ m[0] + m[1]                      # people x slices
def pick(F, y, s, seed):
    sc = np.zeros(len(CS))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=seed).split(F, y * 2 + s):
        for j, C in enumerate(CS): sc[j] += roc_auc_score(y[b], score(F[b], fit(F[a], y[a], C)).mean(1))
    return CS[sc.argmax()]
def site_auc(y, z, s): return float(np.mean([roc_auc_score(y[s == k], z[s == k]) for k in (0, 1)]))
def job(r):
    _, F, y, s = load(); Z = np.zeros(F.shape[:2])
    for a, b in StratifiedKFold(5, shuffle=True, random_state=r).split(F, y * 2 + s):
        Z[b] = score(F[b], fit(F[a], y[a], pick(F[a], y[a], s[a], r)))
    return Z

if __name__ == "__main__":
    ids, F, y, s = load()
    with ProcessPoolExecutor(8) as ex: Zs = np.array(list(ex.map(job, range(10))))
    def summary(get):
        Q = np.array([get(Z) for Z in Zs]); A = [site_auc(y, q, s) for q in Q]
        se, sp = (Q[:, y == 1] > 0).mean(1), (Q[:, y == 0] <= 0).mean(1)
        return {"auc_mean": np.mean(A), "auc_sd": np.std(A), "sensitivity_mean": se.mean(), "sensitivity_sd": se.std(), "specificity_mean": sp.mean(), "specificity_sd": sp.std()}
    full, one = summary(lambda Z: Z.mean(1)), summary(lambda Z: Z[:, 3])
    g = np.random.default_rng(0); B = []
    G = [np.flatnonzero((y == c) & (s == t)) for c in (0, 1) for t in (0, 1)]
    for _ in range(1000):
        k = np.concatenate([g.choice(i, len(i)) for i in G]); B.append(np.mean([site_auc(y[k], Z.mean(1)[k], s[k]) for Z in Zs]))
    full["ci"] = np.percentile(B, [2.5, 97.5]).tolist()
    cross = {}
    for a, n in ((0, "a_to_b"), (1, "b_to_a")):
        t = s == a; cross[n] = roc_auc_score(y[~t], score(F[~t], fit(F[t], y[t], pick(F[t], y[t], s[t], 0))).mean(1))
    tr, te = train_test_split(np.arange(len(y)), test_size=.25, random_state=0, stratify=y * 2 + s)
    C = pick(F[tr], y[tr], s[tr], 0); m = fit(F[tr], y[tr], C); Z = score(F[te], m)
    def held(q):
        p = q > 0; t = y[te] == 1
        return dict(people=len(te), healthy=int((~t).sum()), parkinsons=int(t.sum()), tp=int((p & t).sum()), fn=int((~p & t).sum()), tn=int((~p & ~t).sum()), fp=int((p & ~t).sum()), auc=roc_auc_score(y[te], q))
    bank = F[tr][:, :, 0].reshape(-1, F.shape[-1]); who = np.repeat(tr, F.shape[1]); bank = bank / np.linalg.norm(bank, axis=1, keepdims=True)
    S = 1 - bank @ bank.T; S[who[:, None] == who[None]] = 9
    dmax = 1.15 * np.percentile(np.sort(S, 1)[:, :3].mean(1), 99.5)
    np.savez_compressed(APP + "/models/mri.npz", weight=m[0], bias=m[1], mean=F[tr].mean((0, 1, 2)), bank=bank.astype(np.float16), max_distance=dmax)
    out = dict(people=len(y), people_healthy=int((y == 0).sum()), people_parkinsons=int(y.sum()), trained_on=len(tr), full_scan=full, single_slice=one, **cross, test=held(Z.mean(1)), test_single=held(Z[:, 3]), C=float(C))
    M = json.load(open(APP + "/models/metrics.json")); M["mri_slices"] = out; json.dump(M, open(APP + "/models/metrics.json", "w"), indent=1)
    json.dump({"held_out": ids[te].tolist(), "label": y[te].tolist(), "score": Z.mean(1).tolist(), "middle_slice": Z[:, 3].tolist()}, open(D + "/work/heldout.json", "w"))
    print(json.dumps(out, indent=1), "max distance", dmax)
