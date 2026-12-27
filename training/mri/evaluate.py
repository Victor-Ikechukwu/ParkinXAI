"""Evaluate MRI models under the plan in PLAN.md.
usage: evaluate_mri.py DATA_DIR TEMPLATE.npz TASK   (TASK: cv, perm, cross; results go to DATA_DIR/work)"""
import csv, glob, json, os, sys, warnings
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
D, TPL = sys.argv[1:3]
CS = 10.0 ** np.arange(-3, 3)


def table():
    P = {}
    for ds, k in (("ds000245", "A"), ("ds005892", "B")):
        for r in csv.DictReader(open(f"{D}/{ds}/participants.tsv", encoding="utf-8-sig"), delimiter="\t"):
            i = r["participant_id"]
            y = (i[4:7] != "CTL") if k == "A" else r["group"] != "Control"
            P[f"{k}_{i}"] = (int(y), 0 if k == "A" else 1, float(r.get("Age") or r.get("age")), int((r.get("Gender") or r.get("sex")) == "M"))
    return P


def load():
    P = table()
    with np.load(TPL) as z:
        m = (z["gm"].astype(float) + z["wm"].astype(float))[::2, ::2, ::2] > .2
        g = z["gm"].astype(float)[::2, ::2, ::2] > .15
    ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(D + "/work/pre/*.npz"))
    X = {"grey matter": [], "T1 brightness": []}
    for i in ids:
        with np.load(f"{D}/work/pre/{i}.npz") as z:
            X["grey matter"].append(z["gm"].astype(np.float32)[::2, ::2, ::2][g])
            X["T1 brightness"].append(z["t1"].astype(np.float32)[::2, ::2, ::2][m])
    A = np.array([P[i] for i in ids])
    X = {k: np.array(v) for k, v in X.items()}
    X["age and sex"] = A[:, 2:4].astype(np.float32)
    return ids, X, A[:, 0].astype(int), A[:, 1].astype(int), A[:, 2:4]


def prep(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    ok = sd > 1e-4
    a, b = (Xtr[:, ok] - mu[ok]) / sd[ok], (Xte[:, ok] - mu[ok]) / sd[ok]
    # rotate to the span of the training people: same L2 logistic solution, far faster
    if a.shape[1] > a.shape[0]:
        w, U = np.linalg.eigh(a @ a.T / a.shape[1]); k = w > 1e-6 * w.max()
        V = U[:, k] / np.sqrt(w[k])
        a, b = a @ a.T / a.shape[1] @ V, b @ a.T / a.shape[1] @ V
    return a, b


def lr(C): return LogisticRegression(C=C, class_weight="balanced", max_iter=500)


def fit_predict(Xtr, y, s, Xte, seed=0):
    strat = y * 2 + s; n = min(4, np.bincount(strat)[np.unique(strat)].min())
    sc = np.zeros(len(CS))
    for tr, va in StratifiedKFold(n, shuffle=True, random_state=seed).split(Xtr, strat):
        a, b = prep(Xtr[tr], Xtr[va])
        for j, C in enumerate(CS): sc[j] += roc_auc_score(y[va], lr(C).fit(a, y[tr]).decision_function(b))
    a, b = prep(Xtr, Xte)
    return lr(CS[sc.argmax()]).fit(a, y).decision_function(b), float(CS[sc.argmax()])


def auc_by_site(y, z, s): return float(np.mean([roc_auc_score(y[s == k], z[s == k]) for k in np.unique(s)]))


def cv(X, y, s, seed):
    z = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y * 2 + s):
        z[te] = fit_predict(X[tr], y[tr], s[tr], X[te], seed)[0]
    return z


G = {}
def init(): G["d"] = load()
def job_cv(a): n, r = a; _, X, y, s, _ = G["d"]; return n, r, cv(X[n], y, s, r)
def job_perm(r):
    _, X, y, s, _ = G["d"]; g = np.random.default_rng(1000 + r); q = y.copy()
    for k in (0, 1): q[s == k] = g.permutation(q[s == k])
    return auc_by_site(q, cv(X["grey matter"], q, s, r), s)


if __name__ == "__main__":
    task = sys.argv[3]; ids, X, y, s, _ = load(); out = {}
    print(len(ids), "people", np.bincount(y * 2 + s), {k: v.shape for k, v in X.items()}, flush=True)
    if task == "cross":
        for n in X:
            for a, b in ((0, 1), (1, 0)):
                z, C = fit_predict(X[n][s == a], y[s == a], s[s == a], X[n][s == b])
                yy = y[s == b]; g = np.random.default_rng(0); B = []
                for _ in range(2000):
                    k = g.integers(0, len(yy), len(yy))
                    if 0 < yy[k].sum() < len(k): B.append(roc_auc_score(yy[k], z[k]))
                out[f"{n}: train {'AB'[a]} test {'AB'[b]}"] = dict(auc=roc_auc_score(yy, z), ci=np.percentile(B, [2.5, 97.5]).tolist(), C=C)
    else:
        with ProcessPoolExecutor(4, initializer=init) as ex:
            if task == "cv":
                Z = {n: np.zeros((20, len(y))) for n in X}
                for n, r, z in ex.map(job_cv, [(n, r) for n in X for r in range(20)]): Z[n][r] = z
                for n in X:
                    A = [auc_by_site(y, z, s) for z in Z[n]]; g = np.random.default_rng(0); B = []
                    for _ in range(1000):
                        k = np.concatenate([g.choice(np.flatnonzero((y == c) & (s == t)), ((y == c) & (s == t)).sum()) for c in (0, 1) for t in (0, 1)])
                        B.append(np.mean([auc_by_site(y[k], z[k], s[k]) for z in Z[n][:5]]))
                    P = Z[n] > 0
                    out[n] = dict(auc=float(np.mean(A)), sd=float(np.std(A)), ci=np.percentile(B, [2.5, 97.5]).tolist(),
                                  sensitivity=float(P[:, y == 1].mean()), specificity=float(1 - P[:, y == 0].mean()),
                                  by_site=[float(np.mean([roc_auc_score(y[s == k], z[s == k]) for z in Z[n]])) for k in (0, 1)])
                np.savez(D + "/work/cv_scores.npz", ids=ids, y=y, s=s, **{k.replace(" ", "_"): v for k, v in Z.items()})
            else:
                p = list(ex.map(job_perm, range(200))); out = dict(null=p)
    json.dump(out, open(f"{D}/work/result_{task}.json", "w"), indent=1)
    if task == "perm": print("null mean %.3f, 95th percentile %.3f" % (np.mean(p), np.percentile(p, 95)))
    else: print(json.dumps(out, indent=1))
