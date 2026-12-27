"""Train and evaluate. Every split keeps all samples from one person together.

python training/train.py <uci parkinsons.data> <kaggle drawings folder>
"""
import json, re, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pd_core as core

ROOT = core.ROOT
SEED, REPEATS = 0, 20


def head(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def summary(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel()
    return dict(n=len(y), healthy=int(tn + fp), parkinsons=int(tp + fn), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp), auc=roc_auc_score(y, p))


def cross_validate(X, y, g, C, folds):
    runs = [summary(y, cross_val_predict(head(C), X, y, groups=g, method="predict_proba",
                                         cv=StratifiedGroupKFold(folds, shuffle=True, random_state=s))[:, 1])
            for s in range(REPEATS)]
    out = {f"{k}_{n}": float(f([r[k] for r in runs])) for k in ("sensitivity", "specificity", "auc")
           for n, f in (("mean", np.mean), ("sd", np.std))}
    return dict(out, folds=folds, repeats=REPEATS)


def held_out(g, y):
    """A quarter of the people in each class, chosen once with a fixed seed."""
    rng = np.random.default_rng(SEED)
    test = set()
    for c in (0, 1):
        people = np.array(sorted(set(g[y == c])))
        test |= set(rng.choice(people, max(2, round(len(people) / 4)), replace=False))
    return np.array([i in test for i in g])


def report(X, y, g, C, folds):
    te = held_out(g, y)
    assert not set(g[te]) & set(g[~te])
    m = head(C).fit(X[~te], y[~te])
    met = dict(people=len(set(g)), people_healthy=len(set(g[y == 0])), people_parkinsons=len(set(g[y == 1])),
               samples=len(y), samples_healthy=int((y == 0).sum()), samples_parkinsons=int((y == 1).sum()),
               cv=cross_validate(X, y, g, C, folds),
               test=dict(summary(y[te], m.predict_proba(X[te])[:, 1]), people=len(set(g[te])),
                         people_healthy=len(set(g[te & (y == 0)]))))
    return m, te, met


def train_voice(path):
    d = pd.read_csv(path)
    X, y = d[core.VOICE_FEATURES].values, d.status.values
    g = d.name.str.rsplit("_", n=1).str[0].values
    m, te, met = report(X, y, g, 0.1, 4)
    sc, lr = m[0], m[1]
    (core.MODELS / "voice.json").write_text(json.dumps(dict(
        features=core.VOICE_FEATURES, mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_[0].tolist(),
        intercept=float(lr.intercept_[0]), min=X[~te].min(0).tolist(), max=X[~te].max(0).tolist()), indent=1), encoding="utf-8")
    d[te].groupby(g[te]).head(1)[["name", "status"] + core.VOICE_FEATURES].to_csv(ROOT / "samples/voice_samples.csv", index=False)
    vm = core.VoiceModel()
    assert np.allclose([vm.predict(r).probability
                        for r in d[~te][core.VOICE_FEATURES].to_dict("records")], m.predict_proba(X[~te])[:, 1])
    return met


def train_drawings(root):
    net = models.mobilenet_v2(weights="IMAGENET1K_V1").features.eval()
    torch.onnx.export(net, torch.zeros(1, 3, 224, 224), str(core.MODELS / "mobilenet_v2_features.onnx"),
                      input_names=["image"], output_names=["maps"], opset_version=17, dynamo=False)
    import onnxruntime as ort
    run = ort.InferenceSession(str(core.MODELS / "mobilenet_v2_features.onnx"), providers=["CPUExecutionProvider"])
    out, checks = {}, []
    for kind in ("spiral", "wave"):
        files = sorted(Path(root, kind).glob("*/*/*.png"))
        y = np.array([f.parent.name == "parkinson" for f in files]).astype(int)
        g = np.array([re.match(r"V\d+[HP]", f.name).group(0) for f in files])
        X = np.stack([run.run(None, {"image": core.to_tensor(core.extract_ink(core.read_image(f.read_bytes())))})[0][0].mean((1, 2))
                      for f in files]).astype(float)
        m, te, met = report(X, y, g, 0.01, 5)
        tr = ~te
        w = m[1].coef_[0] / m[0].scale_
        bank = X[tr] / np.linalg.norm(X[tr], axis=1, keepdims=True)
        # How far a genuine drawing by a new person sits from everyone else's.
        loo = [core.nearest_distance(X[tr][i], bank[g[tr] != g[tr][i]]) for i in range(tr.sum())]
        np.savez_compressed(core.MODELS / f"{kind}.npz", weight=w, bias=m[1].intercept_[0] - w @ m[0].mean_,
                            mean=m[0].mean_, bank=bank.astype(np.float32), max_distance=max(loo) * 1.1)
        met["test_rejected"] = int(sum(core.nearest_distance(v, bank) > max(loo) * 1.1 for v in X[te]))
        dst = ROOT / "samples" / kind
        shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
        for person in sorted(set(g[te])):                      # first drawing of every held-out person
            f = files[np.nonzero(g == person)[0][0]]
            shutil.copy(f, dst / f"{f.parent.name}_{f.name}")
        p = m.predict_proba(X)[:, 1]
        checks += [(files[i], kind, p[i]) for i in np.nonzero(te)[0][:6]]
        out[kind] = met
    dm = core.DrawingModel()                                   # saved files must match scikit-learn
    assert all(abs(dm.predict(f.read_bytes(), k).probability - q) < 1e-4 for f, k, q in checks)
    return out


if __name__ == "__main__":
    metrics = dict(voice=train_voice(sys.argv[1]), **train_drawings(sys.argv[2]))
    (ROOT / "models/metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    for k, v in metrics.items():
        print(k, json.dumps(v))
