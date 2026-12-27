"""Turn one T1-weighted head MRI into a smoothed grey-matter map in MNI space.

Shared by training and the app. Every problem raises an error; nothing falls back to "healthy".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk

THREADS = 2


def load_template(path):
    """template.npz: t1, gm, wm (z, y, x, 0..1) at 2 mm, plus origin/spacing/direction in LPS."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k].astype(np.float32) for k in ("t1", "gm", "wm", "head")}
        geo = [tuple(map(float, z[k])) for k in ("origin", "spacing", "direction")]
    return d, geo


def as_image(a, geo):
    im = sitk.GetImageFromArray(np.asarray(a, np.float32))
    im.SetOrigin(geo[0]); im.SetSpacing(geo[1]); im.SetDirection(geo[2])
    return im


def _rescale(im):
    a = sitk.GetArrayViewFromImage(im)
    hi = np.percentile(a[a > a.mean()], 99)
    return sitk.Cast(sitk.Clamp(im / float(hi), sitk.sitkFloat32, 0, 1.5), sitk.sitkFloat32)


def _method(fixed_mask, bins=48, frac=.2):
    r = sitk.ImageRegistrationMethod()
    r.SetGlobalDefaultNumberOfThreads(THREADS)
    r.SetNumberOfThreads(THREADS)
    r.SetMetricAsMattesMutualInformation(bins)
    r.SetMetricFixedMask(fixed_mask)
    r.SetMetricSamplingStrategy(r.RANDOM)
    r.SetMetricSamplingPercentage(frac, 7)
    r.SetInterpolator(sitk.sitkLinear)
    return r


def _fit(r, t, fixed, moving, step, n, shrink, smooth):
    r.SetOptimizerAsRegularStepGradientDescent(step, .005, n, relaxationFactor=.6)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel(shrink); r.SetSmoothingSigmasPerLevel(smooth)
    r.SetInitialTransform(t, inPlace=True)
    r.Execute(fixed, moving)
    return r.GetMetricValue(), t


def _strip(lo, guess, reach):
    """Brain only: tissue near the guessed mask, cut from the scalp by a morphological opening."""
    a = sitk.GetArrayFromImage(lo)
    g = sitk.GetArrayFromImage(guess) > 0
    core = sitk.GetArrayFromImage(sitk.BinaryErode(guess, [5] * 3)) > 0
    if core.sum() < 5000:
        raise ValueError("The brain could not be located in this scan.")
    wm = np.percentile(a[core], 80)
    room = sitk.BinaryDilate(guess, [reach] * 3)
    tissue = sitk.And(room, sitk.BinaryThreshold(lo, float(.45 * wm), float(1.25 * wm), 1, 0))
    for r in (2, 1):
        lab_im = sitk.ConnectedComponent(sitk.BinaryErode(tissue, [r] * 3, sitk.sitkBall))
        lab = sitk.GetArrayFromImage(lab_im)
        size = np.bincount(lab[core & (lab > 0)], minlength=2)
        big = int(size.argmax())
        if (lab == big).sum() > .25 * g.sum():
            break
    # grow the core back only into tissue it touches, never further than the opening removed
    keep = sitk.And(sitk.BinaryDilate(sitk.Equal(lab_im, big), [r + 1] * 3, sitk.sitkBall), room)
    keep = sitk.BinaryFillhole(sitk.BinaryMorphologicalClosing(sitk.Cast(keep, sitk.sitkUInt8), [4] * 3))
    return sitk.Mask(lo, sitk.And(keep, room))


def preprocess(im, template):
    """Return dict with t1 (normalised, MNI), gm (smoothed, modulated), fit (0..1 template match)."""
    d, geo = template
    if im.GetDimension() != 3 or min(im.GetSize()) < 40:
        raise ValueError("This is not a full 3D scan.")
    ext = [s * p for s, p in zip(im.GetSize(), im.GetSpacing())]
    if min(ext) < 100 or max(im.GetSpacing()) > 3.5:
        raise ValueError("The scan does not cover the whole head finely enough. Use a 3D T1-weighted scan.")
    im = sitk.Cast(im, sitk.sitkFloat32)
    # 2 mm working copy
    sz = [int(round(e / 2)) for e in ext]
    lo = sitk.Resample(sitk.SmoothingRecursiveGaussian(im, .8), sz, sitk.Transform(), sitk.sitkLinear,
                       im.GetOrigin(), (2., 2., 2.), im.GetDirection(), 0., sitk.sitkFloat32)
    lo = _rescale(lo)
    head = sitk.OtsuThreshold(lo, 0, 1)
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetNumberOfThreads(THREADS)
    n4.SetMaximumNumberOfIterations([25, 25, 15])
    n4.Execute(sitk.Shrink(lo, [2] * 3), sitk.Shrink(head, [2] * 3))
    lo = _rescale(lo / sitk.Exp(n4.GetLogBiasFieldAsImage(lo)))

    fixed = as_image(d["t1"], geo)
    brain = as_image((d["gm"] + d["wm"] > .2), geo)
    brain = sitk.BinaryFillhole(sitk.Cast(brain, sitk.sitkUInt8))
    near = sitk.BinaryDilate(brain, [3] * 3)

    # 1. head to head (rigid, several starting positions), then affine
    head_t = as_image(d["head"], geo)
    zone = sitk.BinaryDilate(brain, [8] * 3)
    best = None
    geom = sitk.CenteredTransformInitializerFilter
    for how in (geom.GEOMETRY, geom.MOMENTS):
        c = sitk.CenteredTransformInitializer(head_t, lo, sitk.Euler3DTransform(), how)
        for pitch in (-.35, 0, .35):
            for dz in (-25, 10):
                t = sitk.Euler3DTransform(c)
                t.SetRotation(pitch, 0, 0)
                v = list(t.GetTranslation()); v[2] += dz; t.SetTranslation(v)
                t = _fit(_method(zone, 32, .25), t, head_t, lo, 4., 60, [4], [2])
                if best is None or t[0] < best[0]:
                    best = t
    e = best[1]
    aff = sitk.AffineTransform(3)
    aff.SetCenter(e.GetCenter()); aff.SetMatrix(e.GetMatrix()); aff.SetTranslation(e.GetTranslation())
    aff = _fit(_method(zone), aff, head_t, lo, 1., 60, [2], [1])[1]

    # 2. strip the skull in the scan's own space, guided by the roughly aligned template
    strip = lambda t, reach: _strip(lo, sitk.Resample(brain, lo, t.GetInverse(), sitk.sitkNearestNeighbor, 0), reach)
    br = strip(aff, 3)

    # 3. refine brain to brain, now using the brain's outer edge as well
    aff = _fit(_method(near), aff, fixed, br, 1., 120, [2, 1], [1, 0])[1]
    br = strip(aff, 1)
    aff = _fit(_method(near), aff, fixed, br, .5, 80, [1], [0])[1]

    # 4. gentle non-linear step
    bs = sitk.BSplineTransformInitializer(fixed, [7, 8, 7], 3)
    r = _method(near)
    r.SetMovingInitialTransform(aff)
    r.SetInitialTransform(bs, inPlace=True)
    r.SetOptimizerAsLBFGSB(1e-5, 25, 5, 200)
    r.SetShrinkFactorsPerLevel([2]); r.SetSmoothingSigmasPerLevel([1])
    r.Execute(fixed, br)
    lo = br
    warp = sitk.CompositeTransform([aff, bs])
    t1 = sitk.GetArrayFromImage(sitk.Resample(lo, fixed, warp, sitk.sitkLinear, 0.))
    field = sitk.TransformToDisplacementField(bs, sitk.sitkVectorFloat64, fixed.GetSize(), *geo)
    jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field)).clip(.2, 5)

    # tissue classes: Gaussian mixture guided by the template's tissue maps
    m = sitk.GetArrayFromImage(brain) > 0
    g, w = d["gm"][m], d["wm"][m]
    prior = np.stack([np.clip(1 - g - w, .02, 1), np.clip(g, .02, 1), np.clip(w, .02, 1)])
    prior /= prior.sum(0)
    x = t1[m]
    p = prior.copy()
    for _ in range(30):
        n = p.sum(1)
        mu = (p * x).sum(1) / n
        sd = np.sqrt((p * (x - mu[:, None]) ** 2).sum(1) / n).clip(.02)
        p = prior * np.exp(-.5 * ((x - mu[:, None]) / sd[:, None]) ** 2) / sd[:, None]
        p /= p.sum(0) + 1e-12
    if not mu[0] < mu[1] < mu[2]:
        raise ValueError("The tissue contrast is not that of a T1-weighted scan.")
    gm = np.zeros(t1.shape, np.float32); gm[m] = p[1]
    wm = np.zeros(t1.shape, np.float32); wm[m] = p[2]
    fit = float(np.corrcoef(d["t1"][m], x)[0, 1])
    sm = sitk.SmoothingRecursiveGaussian(as_image(gm * jac, geo), 8 / 2.355)
    t1n = np.clip((t1 - mu[0]) / (mu[2] - mu[0]), -.5, 2)
    return {"t1": t1n.astype(np.float32), "gm": sitk.GetArrayFromImage(sm).astype(np.float32),
            "gm_raw": gm, "wm_raw": wm, "fit": fit, "mu": mu}
