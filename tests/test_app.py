import io, json, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import pd_core as core

D, V = core.DrawingModel(), core.VoiceModel()
S = pd.read_csv(ROOT / "samples/voice_samples.csv")

def png(a):
    b = io.BytesIO(); Image.fromarray(a.astype(np.uint8)).save(b, "PNG"); return b.getvalue()

@pytest.mark.parametrize("kind", ["spiral", "wave"])
def test_drawings_give_both_answers_and_beat_chance(kind):
    r = [(f.name.startswith("parkinson"), D.predict(f.read_bytes(), kind)) for f in sorted((ROOT / "samples" / kind).glob("*.png"))]
    assert {x.is_parkinsons for _, x in r} == {True, False}
    assert np.mean([x.is_parkinsons == t for t, x in r]) > .6

def test_voice_gives_both_answers():
    r = [V.predict(x) for x in S.to_dict("records")]
    assert {x.is_parkinsons for x in r} == {True, False}

@pytest.mark.parametrize("kind", ["spiral", "wave"])
def test_drawing_explanation_adds_up(kind):
    h = D.heads[kind]; base = float(h["weight"] @ h["mean"] + h["bias"])
    for f in (ROOT / "samples" / kind).glob("*.png"):
        r = D.predict(f.read_bytes(), kind)
        assert core._sigmoid(r.explanation.sum() + base) == pytest.approx(r.probability, abs=1e-4)

def test_voice_explanation_adds_up():
    r = V.predict(S.iloc[0]); assert core._sigmoid(r.explanation.sum() + V.intercept) == pytest.approx(r.probability)

rng = np.random.default_rng(0)
BAD = {"not an image": b"hello", "empty": b"", "blank": png(np.full((300, 300, 3), 255)), "black": png(np.zeros((300, 300, 3))),
       "tiny": png(np.full((20, 20, 3), 255)), "noise": png(rng.integers(0, 255, (300, 300, 3)))}
@pytest.mark.parametrize("name", BAD)
@pytest.mark.parametrize("kind", ["spiral", "wave"])
def test_bad_images_are_refused(name, kind):
    with pytest.raises(core.InputError): D.predict(BAD[name], kind)

@pytest.mark.parametrize("change", [{"PPE": None}, {"PPE": float("nan")}, {"PPE": "abc"}, {"MDVP:Fo(Hz)": 9999}])
def test_bad_voice_values_are_refused(change):
    with pytest.raises(core.InputError): V.predict(S.iloc[0].to_dict() | change)

def test_missing_voice_column_is_refused():
    with pytest.raises(core.InputError): V.predict({"PPE": .2})

def test_missing_models_raise(tmp_path):
    for m in (core.DrawingModel, core.VoiceModel):
        with pytest.raises(core.ModelError): m(tmp_path)

def test_app_runs():
    from streamlit.testing.v1 import AppTest
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not a.exception
    assert "Not a medical diagnosis" in a.warning[0].value

def test_errors_survive_a_module_reload():
    """Streamlit keeps cached models after reloading code, so old errors must still be caught."""
    import importlib
    old = core.VoiceModel(); importlib.reload(core)
    with pytest.raises(ValueError): old.predict({})
    assert "core.InputError as" not in (ROOT / "app.py").read_text(encoding="utf-8")

MRI = core.MriModel(net=D)
MS = sorted((ROOT / "samples/mri").glob("*.png"))

def test_mri_samples_are_scored_and_explained():
    assert len(MS) == 6
    base = float(MRI.h["weight"] @ MRI.h["mean"] + MRI.h["bias"])
    for f in MS:
        r = MRI.predict(f.read_bytes(), f.name)
        assert core._sigmoid(r.explanation.sum() + base) == pytest.approx(r.probability, abs=1e-3)

@pytest.mark.parametrize("name", BAD)
def test_mri_refuses_bad_images(name):
    with pytest.raises(core.InputError): MRI.predict(BAD[name], "x.png")

@pytest.mark.parametrize("name", ["x.nii", "x.nii.gz"])
def test_mri_refuses_bad_scans(name):
    for d in (b"", b"hello", b"\x1f\x8bbroken"):
        with pytest.raises(core.InputError): MRI.predict(d, name)

def test_mri_refuses_drawings():
    for f in (ROOT / "samples").glob("[sw]*/*.png"):
        with pytest.raises(core.InputError): MRI.predict(f.read_bytes(), f.name)

def test_mri_missing_model_raises(tmp_path):
    with pytest.raises(core.ModelError): core.MriModel(tmp_path, net=D)

SCAN = core.ScanModel(slices=MRI)

def test_scan_samples_match_the_evaluated_model():
    want = {"healthy_CTL01": .51, "healthy_MJF040": .11, "healthy_MJF072": .44, "parkinson_MJF019": .52,
            "parkinson_MJF035": .59, "parkinson_ODP15": .58}
    got = {f.stem: SCAN.predict_features(np.load(f)).probability for f in (ROOT / "samples/mri").glob("*.npz")}
    assert got == pytest.approx(want, abs=.006)

@pytest.mark.parametrize("data", [b"", b"hello", b"\x1f\x8bbroken"])
def test_scan_model_refuses_bad_files(data):
    with pytest.raises(core.InputError): SCAN.predict(data)

def test_scan_model_missing_raises(tmp_path):
    with pytest.raises(core.ModelError): core.ScanModel(tmp_path, slices=MRI)

def test_mri_tab_shows_accuracy_and_unclear():
    from streamlit.testing.v1 import AppTest
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    text = " ".join(i.value for i in a.tabs[2].info)
    assert not a.exception and "14 right, 7 wrong, 4 unclear" in text and "Unclear result" in text

def test_mri_tab_reports_the_third_hospital():
    from streamlit.testing.v1 import AppTest
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not a.exception and "cleared only 5 of 14" in a.tabs[2].warning[0].value
