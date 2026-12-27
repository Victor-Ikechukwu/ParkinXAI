import json

import numpy as np
import pandas as pd
import streamlit as st

import pd_core as core

st.set_page_config(page_title="Parkinson's pattern detection", page_icon="🌀", layout="wide")

TEAM = [("Thimmaraju G", "4MU23IS049"), ("Sheeba Fathima", "4MU23IS043"),
        ("Archana TS", "4MU23IS003"), ("Harshith Kumar", "4MU23IS019")]


# Below, errors are caught by their built-in base class. After a live reload the cached
# models still raise the old copy of core.InputError, which the new name would not match.
@st.cache_resource(show_spinner="Loading the drawing model...")
def drawing_model():
    return core.DrawingModel()


@st.cache_resource
def mri_model():
    return core.MriModel(net=drawing_model())


@st.cache_resource
def scan_model():
    return core.ScanModel(slices=mri_model())


@st.cache_data(show_spinner=False, max_entries=5)
def scan_features(data):
    return scan_model().features(data)


@st.cache_resource
def voice_model():
    return core.VoiceModel()


def metrics():
    return json.loads((core.MODELS / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def voice_samples():
    return pd.read_csv(core.ROOT / "samples/voice_samples.csv")


def load(factory):
    try:
        return factory()
    except RuntimeError as e:
        st.error(f"**No prediction is available.** {e}")
        return None


def show_result(r, truth=None):
    if r.is_parkinsons:
        st.warning(f"### Parkinson's pattern detected\nModel score: **{r.probability:.0%}** (50% or more counts as Parkinson's)")
    else:
        st.success(f"### No Parkinson's pattern detected\nModel score: **{r.probability:.0%}** (50% or more counts as Parkinson's)")
    if truth is not None:
        ok = truth == r.is_parkinsons
        st.markdown(f"Known label: **{'Parkinson’s' if truth else 'healthy'}**. The model is "
                    f"**{'right' if ok else 'wrong'}** on this sample.")
    if 0.35 <= r.probability <= 0.65:
        st.info("This score is close to 50%, so treat the result as uncertain.")
    for w in r.warnings:
        st.info(w)


def drawing_tab():
    st.subheader("Spiral and wave drawings")
    st.write("Upload a hand-drawn spiral or wave, or try a sample. The model looks only at the pen line, not the paper.")
    kind = st.radio("Drawing type", ["spiral", "wave"], horizontal=True, format_func=str.capitalize)
    source = st.radio("Image source", ["Sample", "Upload"], horizontal=True)
    data = truth = None
    if source == "Sample":
        files = sorted((core.ROOT / "samples" / kind).glob("*.png"))
        f = st.selectbox("Sample (from people the model never saw in training)", files,
                         format_func=lambda p: f"{'Parkinson’s' if p.name.startswith('p') else 'Healthy'}: {p.stem.split('_')[1]}")
        if f:
            data, truth = f.read_bytes(), f.name.startswith("parkinson")
    else:
        up = st.file_uploader(f"Photo or scan of a {kind} on light paper", type=["png", "jpg", "jpeg", "webp"], key=kind)
        data = up.getvalue() if up else None
    if data is None:
        return
    model = load(drawing_model)
    if model is None:
        return
    try:
        r = model.predict(data, kind)
    except ValueError as e:
        st.error(f"**Not scored.** {e}")
        return
    show_result(r, truth)
    a, b, c = st.columns(3)
    a.image(data, caption="Original", width="stretch")
    b.image(r.ink, caption="Pen line used by the model", width="stretch")
    c.image(core.overlay(r.ink, r.explanation), width="stretch",
            caption="Why: red parts raised the Parkinson's score, blue parts lowered it")


def show_voice(model, values, truth=None):
    try:
        r = model.predict(values)
    except ValueError as e:
        st.error(f"**Not scored.** {e}")
        return
    show_result(r, truth)
    s = pd.Series(r.explanation, index=core.VOICE_FEATURES)
    s = s[s.abs().sort_values(ascending=False).index][:10]
    st.markdown("**Why:** the ten measurements with the most influence. Positive values raised the Parkinson's score, "
                "negative values lowered it.")
    st.bar_chart(pd.DataFrame({"Influence (log-odds)": s}), horizontal=True, sort=False)


def voice_tab():
    st.subheader("Voice measurements")
    st.write("This model reads 22 acoustic measurements, such as jitter and shimmer, not raw audio recordings.")
    model = load(voice_model)
    if model is None:
        return
    mode = st.radio("Input", ["Sample", "Type values", "CSV file"], horizontal=True)
    d = voice_samples()
    if mode == "CSV file":
        st.caption("Use the UCI column names, one recording per row.")
        st.download_button("Download an example CSV", d.drop(columns="status").to_csv(index=False), "voice_example.csv")
        up = st.file_uploader("CSV file", type="csv")
        if not up:
            return
        try:
            t = pd.read_csv(up)
        except Exception:
            st.error("**Not scored.** This file could not be read as a CSV.")
            return
        if t.empty:
            st.error("**Not scored.** The file has no rows.")
            return
        rows = []
        for i, rec in enumerate(t.head(500).to_dict("records")):
            row = {"Recording": rec.get("name", i + 1)}
            try:
                r = model.predict(rec)
                row |= {"Result": "Parkinson's pattern" if r.is_parkinsons else "No Parkinson's pattern",
                        "Score": f"{r.probability:.0%}", "Note": " ".join(r.warnings)}
            except ValueError as e:
                row |= {"Result": "Not scored", "Score": "", "Note": str(e)}
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        if len(t) > 500:
            st.info("Only the first 500 rows were scored.")
        return
    i = st.selectbox("Sample (from people the model never saw in training)", d.index,
                     format_func=lambda i: f"{'Parkinson’s' if d.status[i] else 'Healthy'}: {d.name[i]}")
    rec = d.loc[i, core.VOICE_FEATURES].to_dict()
    if mode == "Sample":
        show_voice(model, rec, bool(d.status[i]))
        return
    with st.form("voice"):
        cols, vals = st.columns(4), {}
        for n, f in enumerate(core.VOICE_FEATURES):
            vals[f] = cols[n % 4].number_input(f, value=float(rec[f]), format="%.6f", key=f"{f}-{i}")
        if st.form_submit_button("Predict", type="primary"):
            show_voice(model, vals)


def show_mri_result(r, truth=None):
    if .45 <= r.probability <= .55:
        st.info(f"### Unclear result\nModel score: **{r.probability:.0%}**. Scores from 45% to 55% are too close to call.")
        if truth is not None:
            st.markdown(f"Known label: **{'Parkinson’s' if truth else 'healthy'}**. The model gave no clear answer on this sample.")
    else:
        show_result(r, truth)
    a, b = st.columns(2)
    a.image(r.ink, caption="Brain level shown", width="stretch")
    b.image(core.overlay_mri(r.ink, r.explanation), width="stretch",
            caption="Why: red parts raised the Parkinson's score, blue parts lowered it. This shows what the model used, "
                    "not where disease is.")


def mri_tab():
    t = metrics()["mri_slices"]
    full, one = t["test"], t["test_single"]
    st.subheader("Brain MRI (experimental)")
    st.info(f"**Accuracy on {full['people']} people the model had never seen.** Full scans: {full['clear_right']} right, "
            f"{full['clear_wrong']} wrong, {full['unclear']} unclear. Single pictures: {one['clear_right']} right, "
            f"{one['clear_wrong']} wrong, {one['unclear']} unclear. Expect mistakes, and use a full scan when you can.")
    h = t["third_hospital"]
    st.warning(f"**Weaker on scans from elsewhere.** At a third hospital it had never seen, full scans found {h['tp']} of "
               f"{h['parkinsons']} people with Parkinson's but cleared only {h['tn']} of {h['healthy']} healthy people.")
    source = st.radio("MRI source", ["Sample", "Upload"], horizontal=True)
    try:
        if source == "Sample":
            files = sorted((core.ROOT / "samples/mri").glob("*.npz"))
            f = st.selectbox("Full-scan sample (from people the model never saw in training)", files,
                             format_func=lambda p: f"{'Parkinson’s' if p.name.startswith('p') else 'Healthy'}: {p.stem.split('_')[1]}")
            model = load(scan_model)
            if f and model:
                with np.load(f, allow_pickle=False) as z:
                    show_mri_result(model.predict_features(z), f.name.startswith("parkinson"))
        else:
            st.write("Upload a full T1 scan (.nii or .nii.gz), or one top-down T1 slice through the middle of the brain "
                     "(PNG or JPG).")
            up = st.file_uploader("MRI picture or scan", type=["png", "jpg", "jpeg", "nii", "gz"], key="mri", max_upload_size=60)
            if up and up.name.lower().endswith((".nii", ".nii.gz")):
                model = load(scan_model)
                if model:
                    with st.spinner("Lining up the brain and removing the skull. This takes about a minute..."):
                        r = model.predict_features(scan_features(up.getvalue()))
                    show_mri_result(r)
            elif up:
                model = load(mri_model)
                if model:
                    show_mri_result(model.predict(up.getvalue(), up.name))
    except ValueError as e:
        st.error(f"**Not scored.** {e}")
    st.caption(f"Trained on {t['trained_on']} people and tested on {full['people']} others, from two hospitals.")
    with st.expander("Other MRI models we tested"):
        m = metrics()["mri"]
        st.markdown(f"""
Before the model used above, we tested whole-brain models on full 3D T1 brain scans of {m['people']} people ({m['healthy']} healthy, {m['parkinsons']} with
Parkinson's) from two hospitals. The model was always tested on people it had not seen. The pass mark was set before training.

**AUC** runs from 0 to 1. A score of 0.50 is guessing and 1.00 is perfect.
""")
        row = lambda name, r: {"Model": name, "New people, both hospitals": f"{r['auc']:.2f}",
                               "Trained at A, tested at B": f"{r['a_to_b']:.2f}", "Trained at B, tested at A": f"{r['b_to_a']:.2f}"}
        st.table(pd.DataFrame([row("Grey matter (the planned model)", m["planned"]),
                               row("Scan brightness (extra check)", m["extra"]),
                               row("Age and sex only", m["age_sex"]),
                               {"Model": "Pass mark", "New people, both hospitals": "0.65", "Trained at A, tested at B": "0.60",
                                "Trained at B, tested at A": "0.60"}]).set_index("Model"))
        e = m["extra"]
        st.markdown(f"""
- **The planned model failed**, so it is not used here. Its result on new people could be chance, and it did not carry over between hospitals.
- **The extra check looked better but is not usable.** It cleared only {e['specificity']:.0%} of healthy people and fell to
  guessing when trained at hospital A and tested at B.
- **The original project's MRI models are not used.** They detected 0 of 111 Parkinson's images.

Parkinson's is hard to see on routine T1 scans, and {m['people']} people is a small number. A reliable model would need many more
people, and probably scan types that show the affected brain area better.
""")


def metrics_tab():
    st.subheader("How well it works")
    st.write("Each test uses people the model never saw. These are small datasets, so expect real-world results to be worse.")
    M, rows, tests = metrics(), [], []
    for k, name in (("spiral", "Spiral drawings"), ("wave", "Wave drawings"), ("voice", "Voice measurements")):
        m, cv, t = M[k], M[k]["cv"], M[k]["test"]
        pm = lambda q: f"{cv[q + '_mean']:.0%} ± {cv[q + '_sd']:.0%}"
        rows.append({"Model": name, "People (healthy / Parkinson's)": f"{m['people_healthy']} / {m['people_parkinsons']}",
                     "Samples (healthy / Parkinson's)": f"{m['samples_healthy']} / {m['samples_parkinsons']}",
                     "Parkinson's found (sensitivity)": pm("sensitivity"), "Healthy cleared (specificity)": pm("specificity"),
                     "AUC": f"{cv['auc_mean']:.2f}"})
        tests.append({"Model": name, "People tested": t["people"], "Parkinson's found": f"{t['tp']} of {t['parkinsons']}",
                      "Parkinson's missed": t["fn"], "Healthy cleared": f"{t['tn']} of {t['healthy']}", "False alarms": t["fp"]})
    m, f = M["mri_slices"], M["mri_slices"]["full_scan"]
    n = f"{m['people_healthy']} / {m['people_parkinsons']}"
    rows.append({"Model": "Brain MRI, full scan (experimental)", "People (healthy / Parkinson's)": n, "Samples (healthy / Parkinson's)": n,
                 "Parkinson's found (sensitivity)": f"{f['sensitivity_mean']:.0%} ± {f['sensitivity_sd']:.0%}",
                 "Healthy cleared (specificity)": f"{f['specificity_mean']:.0%} ± {f['specificity_sd']:.0%}", "AUC": f"{f['auc_mean']:.2f}"})
    t = m["test"]
    tests.append({"Model": "Brain MRI, full scan (experimental)", "People tested": t["people"], "Parkinson's found": f"{t['tp']} of {t['parkinsons']}",
                  "Parkinson's missed": t["fn"], "Healthy cleared": f"{t['tn']} of {t['healthy']}", "False alarms": t["fp"]})
    st.markdown("**Cross-validation, split by person** (average of 20 repeats, 12 for MRI, ± is the spread between repeats)")
    st.table(pd.DataFrame(rows).set_index("Model"))
    st.markdown("**The models in this app, on a quarter of the people held back from training**")
    st.table(pd.DataFrame(tests).set_index("Model"))
    st.caption(f"The app's input check would refuse to score {M['spiral']['test_rejected']} spiral and "
               f"{M['wave']['test_rejected']} wave drawings in this table as too unlike the training drawings. "
               "They are still counted above.")
    st.warning("The MRI model is weak and makes many mistakes. The voice model is also weak. It gives false alarms on many healthy recordings, partly because the dataset has "
               "only 8 healthy people. The drawing models are the stronger part of this demo.")


def about_tab():
    st.subheader("Project team")
    for c, (n, r) in zip(st.columns(4), TEAM):
        c.markdown(f"**{n}**  \n{r}")
    st.subheader("Sources")
    st.markdown("""
- Drawings: Zham et al. (2017), *Frontiers in Neurology* 8:435, shared on
  [Kaggle by K Scott Mader](https://www.kaggle.com/datasets/kmader/parkinsons-drawings) under CC BY-NC-ND 4.0.
  Sample images are unmodified copies.
- Voice: Little et al. (2007), [UCI Parkinsons dataset](https://archive.ics.uci.edu/dataset/174/parkinsons), CC BY 4.0.
- MRI third-hospital test: Tessa et al., OpenNeuro [ds001354](https://openneuro.org/datasets/ds001354), CC BY 4.0. None of its
  scans are included.
- MRI: OpenNeuro [ds000245](https://openneuro.org/datasets/ds000245) and
  [ds005892](https://openneuro.org/datasets/ds005892), CC0. Sample pictures are single slices from these scans.
- Based on [NeuroAid](https://github.com/SrujanVN/Early-Parkinson-s-Detection-Analysis-via-xAI) by Rushika K Shankar,
  Ronith D Singh, Yashas M Samrat and Srujan V N. The prediction code and models here are new.

Uploads are processed in memory to make the prediction. This app does not save them.
""")


st.title("Parkinson's pattern detection with explainable AI")
st.warning("**Student research demo. Not a medical diagnosis.** Do not use it to make health decisions. "
           "If you are worried about symptoms, see a doctor.", icon="⚠️")
for tab, body in zip(st.tabs(["Drawing test", "Voice measurements", "Brain MRI", "How well it works", "About"]),
                     (drawing_tab, voice_tab, mri_tab, metrics_tab, about_tab)):
    with tab:
        body()
st.divider()
st.caption("Team: " + " · ".join(f"{n} ({r})" for n, r in TEAM))
