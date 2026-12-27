"""Prediction and explanation code shared by training, tests and the app.

Every problem raises InputError or ModelError. Nothing here ever falls back to
a "healthy" answer.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
VOICE_FEATURES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)", "MDVP:Jitter(%)", "MDVP:Jitter(Abs)",
    "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP", "MDVP:Shimmer", "MDVP:Shimmer(dB)",
    "Shimmer:APQ3", "Shimmer:APQ5", "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR",
    "RPDE", "DFA", "spread1", "spread2", "D2", "PPE",
]


class InputError(ValueError):
    """The input cannot be scored. The message is safe to show to the user."""


class ModelError(RuntimeError):
    """A model file is missing or damaged."""


@dataclass
class Result:
    probability: float                      # P(Parkinson's group)
    explanation: np.ndarray                 # log-odds contributions
    warnings: list[str] = field(default_factory=list)
    ink: np.ndarray | None = None           # what the drawing model saw

    @property
    def is_parkinsons(self) -> bool:
        return self.probability >= 0.5


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------- drawings
def read_image(data: bytes) -> np.ndarray:
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        im = im.convert("RGB")
    except Exception as e:
        raise InputError("This file could not be read as an image.") from e
    if min(im.size) < 100:
        raise InputError("The image is too small. Use at least 100 x 100 pixels.")
    im.thumbnail((1200, 1200))
    return np.array(im)


def extract_ink(rgb: np.ndarray) -> np.ndarray:
    """Isolate the pen line, crop it and centre it on a white 224 x 224 square."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if np.median(gray) < 90:
        raise InputError("The background is dark. Use a photo or scan of a pen or pencil drawing on light paper.")
    k = min(max(31, (min(gray.shape) // 6) | 1), 255)
    diff = cv2.GaussianBlur(cv2.subtract(cv2.medianBlur(gray, k), gray), (3, 3), 0)
    t, ink = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if t < 6:
        raise InputError("No drawing was found. The page looks blank.")
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = [i for i in range(1, n) if st[i, 4] >= 0.02 * st[1:, 4].max()]
    ink = np.isin(lab, keep).astype(np.uint8) * 255
    y, x = np.nonzero(ink)
    ink = ink[y.min():y.max() + 1, x.min():x.max() + 1]
    if max(ink.shape) < 0.25 * max(gray.shape):
        raise InputError("The drawing is too small in the picture. Crop closer to it.")
    side = max(ink.shape)
    sq = np.zeros((side, side), np.uint8)
    a, b = (side - ink.shape[0]) // 2, (side - ink.shape[1]) // 2
    sq[a:a + ink.shape[0], b:b + ink.shape[1]] = ink
    sq = cv2.resize(sq, (200, 200), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(255 - cv2.copyMakeBorder(sq, 12, 12, 12, 12, cv2.BORDER_CONSTANT), cv2.COLOR_GRAY2RGB)


def to_tensor(ink: np.ndarray) -> np.ndarray:
    return ((ink / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def nearest_distance(v: np.ndarray, bank: np.ndarray) -> float:
    """Mean cosine distance to the three closest training drawings."""
    v = v / np.linalg.norm(v)
    return float(np.sort(1 - bank @ v)[:3].mean())


class DrawingModel:
    def __init__(self, models_dir: Path = MODELS):
        try:
            import onnxruntime as ort
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = 2
            self.net = ort.InferenceSession(str(models_dir / "mobilenet_v2_features.onnx"), opt,
                                            providers=["CPUExecutionProvider"])
            self.heads = {}
            for kind in ("spiral", "wave"):
                with np.load(models_dir / f"{kind}.npz", allow_pickle=False) as z:
                    self.heads[kind] = {k: z[k] for k in ("weight", "bias", "mean", "bank", "max_distance")}
        except Exception as e:
            raise ModelError(f"The drawing model could not be loaded: {e}") from e

    def feature_maps(self, ink: np.ndarray) -> np.ndarray:
        return self.net.run(None, {"image": to_tensor(ink)})[0][0]      # 1280 x 7 x 7

    def predict(self, data: bytes, kind: str) -> Result:
        h = self.heads[kind]
        ink = extract_ink(read_image(data))
        maps = self.feature_maps(ink)
        v = maps.mean((1, 2))
        if nearest_distance(v, h["bank"]) > float(h["max_distance"]):
            raise InputError(f"This does not look like the {kind} drawings the model was trained on, so it was not "
                             f"scored. Check the drawing type, and use a plain hand-drawn {kind} on light paper.")
        logit = float(h["weight"] @ v + h["bias"])
        # Exact class activation map: its sum plus one constant is the log-odds.
        cam = np.tensordot(h["weight"], maps - h["mean"][:, None, None], axes=1) / maps[0].size
        return Result(float(_sigmoid(logit)), cam, ink=ink)


def overlay(ink: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Red raises the Parkinson's score, blue lowers it."""
    c = cv2.resize(cam.astype(np.float32), ink.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    c = np.clip(c / (np.abs(c).max() + 1e-9), -1, 1)[..., None]
    colour = np.where(c > 0, np.array([214, 60, 50]), np.array([40, 100, 200]))
    a = 0.55 * np.abs(c)
    return ((ink * (1 - a) + colour * a) * (ink / 255.0)).clip(0, 255).astype(np.uint8)


# ------------------------------------------------------------------- voice
class VoiceModel:
    def __init__(self, models_dir: Path = MODELS):
        try:
            m = json.loads((models_dir / "voice.json").read_text(encoding="utf-8"))
            if m["features"] != VOICE_FEATURES:
                raise ValueError("feature order does not match")
            self.mean, self.scale, self.coef, self.lo, self.hi = (
                np.array(m[k], float) for k in ("mean", "scale", "coef", "min", "max"))
            self.intercept = float(m["intercept"])
        except Exception as e:
            raise ModelError(f"The voice model could not be loaded: {e}") from e

    def predict(self, values: dict) -> Result:
        missing = [f for f in VOICE_FEATURES if f not in values]
        if missing:
            raise InputError("Missing measurements: " + ", ".join(missing))
        try:
            x = np.array([float(values[f]) for f in VOICE_FEATURES])
        except (TypeError, ValueError) as e:
            raise InputError("Every measurement must be a number.") from e
        if not np.isfinite(x).all():
            raise InputError("Empty or invalid value for: "
                             + ", ".join(f for f, v in zip(VOICE_FEATURES, x) if not np.isfinite(v)))
        span = self.hi - self.lo
        bad = [f for f, v, a, b in zip(VOICE_FEATURES, x, self.lo - span, self.hi + span) if not a <= v <= b]
        if bad:
            raise InputError("Far outside the range the model was trained on, so not scored: " + ", ".join(bad))
        out = [f for f, v, a, b in zip(VOICE_FEATURES, x, self.lo, self.hi) if not a <= v <= b]
        contrib = self.coef * (x - self.mean) / self.scale
        warn = ["Outside the training range, so less reliable: " + ", ".join(out)] if out else []
        return Result(float(_sigmoid(contrib.sum() + self.intercept)), contrib, warn)


# -------------------------------------------------------------------- MRI
LEVELS_MM = (55, 60, 65, 70, 75, 80, 85)        # axial slices, measured down from the top of the head


def prepare_slice(gray: np.ndarray) -> np.ndarray:
    """Crop the head from one top-down slice, even out brightness, centre it on a black 224 x 224 square."""
    g = np.asarray(gray, np.float32)
    g = g - np.percentile(g, 1)
    top = np.percentile(g, 99)
    if top <= 0:
        raise InputError("The picture looks blank.")
    if np.median(np.r_[g[0], g[-1], g[:, 0], g[:, -1]]) > .25 * top:
        raise InputError("This does not look like an MRI slice. Use a brain picture on a black background.")
    m = cv2.morphologyEx((g > .12 * top).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        raise InputError("No head was found in the picture.")
    i = 1 + int(st[1:, 4].argmax())
    x, y, w, h, area = st[i]
    if max(w, h) < .3 * max(g.shape) or min(w, h) < 40:
        raise InputError("The head is too small in the picture. Crop closer to it.")
    if not .6 < w / h < 1.15:
        raise InputError("This is not a single top-down brain slice with the face pointing up.")
    c = g[y:y + h, x:x + w]
    mid = c[h // 4:3 * h // 4, w // 4:3 * w // 4]
    ref = np.percentile(mid, 90)
    if ref <= 0:
        raise InputError("The middle of the picture is empty, so this does not look like a brain slice.")
    c = (c / ref).clip(0, 1.5) / 1.5
    side = max(w, h)
    sq = np.zeros((side, side), np.float32)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = c
    sq = cv2.resize(sq, (200, 200), interpolation=cv2.INTER_AREA)
    sq = cv2.copyMakeBorder((sq * 255).astype(np.uint8), 12, 12, 12, 12, cv2.BORDER_CONSTANT)
    return cv2.cvtColor(sq, cv2.COLOR_GRAY2RGB)


def read_nifti(data: bytes, volume: bool = False):
    """Top-down slices around the deep brain from a 3D NIfTI scan, face pointing up."""
    import gzip
    import nibabel as nib
    try:
        if data[:2] == b"\x1f\x8b":
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
                data = f.read(400_000_001)
            if len(data) > 400_000_000:
                raise InputError("This scan file is too large.")
        im = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(data))
        a = np.squeeze(np.asarray(im.dataobj, np.float32))
        zoom = im.header.get_zooms()[:3]
    except InputError:
        raise
    except Exception as e:
        raise InputError("This file could not be read as a NIfTI scan.") from e
    if a.ndim != 3:
        raise InputError("This is not one 3D scan. Use a single T1 scan of the head.")
    if volume:
        return a, im.affine
    if min(n * z for n, z in zip(a.shape, zoom)) < 100 or not np.isfinite(a).all():
        raise InputError("The scan does not cover the whole head.")
    level = .12 * np.percentile(a, 99)
    area = (a > level).sum((0, 1)) * zoom[0] * zoom[1]
    big = np.flatnonzero(area > 2500)
    if not len(big):
        raise InputError("No head was found in the scan.")
    out = []
    for mm in LEVELS_MM:
        k = int(round(big[-1] - mm / zoom[2]))
        if k < 0:
            raise InputError("The scan does not cover the whole head.")
        s = np.rot90(a[:, :, k])
        h, w = int(round(s.shape[0] * zoom[1])), int(round(s.shape[1] * zoom[0]))
        out.append(cv2.resize(np.ascontiguousarray(s), (w, h), interpolation=cv2.INTER_LINEAR))
    return out


class MriModel:
    """Experimental. Accuracy is limited: see models/metrics.json."""

    def __init__(self, models_dir: Path = MODELS, net=None):
        try:
            self.maps = (net or DrawingModel(models_dir)).feature_maps
            with np.load(models_dir / "mri.npz", allow_pickle=False) as z:
                self.h = {k: z[k] for k in ("weight", "bias", "mean", "bank", "max_distance")}
        except ModelError:
            raise
        except Exception as e:
            raise ModelError(f"The MRI model could not be loaded: {e}") from e

    def predict(self, data: bytes, name: str = "") -> Result:
        h = self.h
        if name.lower().endswith((".nii", ".nii.gz")):
            slices = read_nifti(data)
        else:
            rgb = read_image(data)
            if np.abs(rgb.astype(int) - rgb.mean(2, keepdims=True)).mean() > 12:
                raise InputError("This is a colour picture. Use a black-and-white MRI slice.")
            slices = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)]
        pics = [prepare_slice(s) for s in slices]
        maps = [self.maps(p) for p in pics]
        vecs = [m.mean((1, 2)) for m in maps]
        if np.median([nearest_distance(v, h["bank"]) for v in vecs]) > float(h["max_distance"]):
            raise InputError("This does not look like the scans the model was trained on, so it was not scored. Use a "
                             "T1-weighted, top-down slice through the middle of the brain, or a full T1 scan (.nii).")
        logit = float(np.mean([h["weight"] @ v + h["bias"] for v in vecs]))
        k = len(pics) // 2
        cam = np.tensordot(h["weight"], maps[k] - h["mean"][:, None, None], axes=1) / maps[k][0].size
        note = ["Only one slice was given. A full scan (.nii) uses seven slices."] if len(pics) == 1 else []
        return Result(float(_sigmoid(logit)), cam, note, ink=pics[k])


class ScanModel:
    """Full 3D T1 scans: grey matter, scan brightness and picture features combined. Experimental."""

    def __init__(self, models_dir: Path = MODELS, slices=None):
        try:
            import mri_core
            self.slices = slices or MriModel(models_dir)
            self.template = mri_core.load_template(models_dir / "mri_template.npz")
            with np.load(models_dir / "mri_scan.npz", allow_pickle=False) as z:
                self.h = {k: z[k] for k in z.files}
            d = self.template[0]
            self.mask = (d["gm"].astype(float) + d["wm"].astype(float))[::2, ::2, ::2] > .2
            if self.mask.sum() != len(self.h["w_gm"]):
                raise ValueError("the template and the model do not match")
        except ModelError:
            raise
        except Exception as e:
            raise ModelError(f"The MRI scan model could not be loaded: {e}") from e

    def features(self, data: bytes) -> dict:
        """Takes about a minute: lines the brain up with a standard one and removes the skull."""
        import SimpleITK as sitk
        import mri_core
        vecs = [self.slices.maps(prepare_slice(s)).mean((1, 2)) for s in read_nifti(data)]
        if np.median([nearest_distance(v, self.slices.h["bank"]) for v in vecs]) > float(self.slices.h["max_distance"]):
            raise InputError("This does not look like the T1 scans the model was trained on, so it was not scored.")
        flip = [self.slices.maps(prepare_slice(s)[:, ::-1].copy()).mean((1, 2)) for s in read_nifti(data)]
        a, affine = read_nifti(data, volume=True)
        im = sitk.GetImageFromArray(np.ascontiguousarray(a.transpose(2, 1, 0)))
        lps = np.diag([-1., -1., 1.]) @ affine[:3, :3]
        zoom = np.linalg.norm(lps, axis=0)
        im.SetSpacing(zoom.tolist())
        im.SetDirection((lps / zoom).ravel().tolist())
        im.SetOrigin((np.array([-1., -1., 1.]) * affine[:3, 3]).tolist())
        try:
            r = mri_core.preprocess(im, self.template)
        except InputError:
            raise
        except Exception as e:
            raise InputError("The brain could not be lined up with the reference, so the scan was not scored.") from e
        if r["fit"] < .6:
            raise InputError("The brain could not be lined up well enough with the reference, so the scan was not scored.")
        t1 = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(sitk.GetImageFromArray(r["t1"]), 1.5))
        return {"gm": r["gm"][::2, ::2, ::2][self.mask], "t1": t1[::2, ::2, ::2][self.mask],
                "net": np.mean(vecs + flip, axis=0), "view": r["t1"][45]}

    def predict_features(self, f: dict) -> Result:
        h = self.h
        part = {k: (np.asarray(f[k], float) - h["m_" + k]) * h["w_" + k] for k in ("gm", "t1", "net")}
        logit = float(h["bias"]) + sum(p.sum() for p in part.values())
        if not np.isfinite(logit):
            raise InputError("The scan holds invalid values.")
        vol = np.zeros(self.mask.shape, np.float32)
        vol[self.mask] = part["gm"] + part["t1"]
        v = np.asarray(f["view"], np.float32)[::-1].clip(0, 1.4) / 1.4 * 255
        size = (v.shape[1] * 3, v.shape[0] * 3)
        pic = cv2.cvtColor(cv2.resize(v, size, interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        level = cv2.GaussianBlur(vol[21:25].sum(0), (0, 0), 1.5)[::-1].copy()
        return Result(float(_sigmoid(logit)), level, ink=pic)

    def predict(self, data: bytes) -> Result:
        return self.predict_features(self.features(data))


def overlay_mri(pic: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Red raises the Parkinson's score, blue lowers it."""
    c = cv2.resize(cam.astype(np.float32), pic.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    c = np.clip(c / (np.abs(c).max() + 1e-9), -1, 1)[..., None]
    colour = np.where(c > 0, np.array([230, 60, 50]), np.array([50, 110, 230]))
    a = .55 * np.abs(c) * (pic.max(2, keepdims=True) > 20)
    return (pic * (1 - a) + colour * a).clip(0, 255).astype(np.uint8)
