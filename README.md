# Parkinson's pattern detection with explainable AI

A Streamlit demo that scores hand-drawn spirals and waves, and voice measurements, for patterns seen in Parkinson's
disease, and shows what drove each score.

> **Student research demo. Not a medical diagnosis.**

**Team:** Thimmaraju G (4MU23IS049), Sheeba Fathima (4MU23IS043), Archana TS (4MU23IS003), Harshith Kumar (4MU23IS019)

## Run it on Windows

Double-click `run_app.bat`. The app opens in your browser at http://localhost:8517 and can only be reached from this
computer. Close the black window to stop it.

On a new computer, or if the launcher says the app is not installed, double-click `setup.bat` first. It needs Python 3.12
and the internet.

On other systems: `pip install -r requirements.txt`, then `streamlit run app.py`.

## Why the original app always said "Normal"

This project starts from [NeuroAid](https://github.com/SrujanVN/Early-Parkinson-s-Detection-Analysis-via-xAI) by
Rushika K Shankar, Ronith D Singh, Yashas M Samrat and Srujan V N. We ran its own prediction code on public labelled data.

| Part | What we found |
|---|---|
| MRI | The four saved models together detected 0 of 111 Parkinson's images. Seven ways of preparing the image did not help. |
| MRI labels | Only a Parkinson's score above 50% counted, so images the models marked "unknown" were shown as "Normal". |
| MRI shortcut | Uploads close to five stored image fingerprints got fixed Parkinson's scores without using the models. |
| MRI "LIME" | The picture only coloured bright and dark pixels. It did not use the models. |
| Voice | The voice models were never called. Results came from a random generator seeded by the file, plus a loudness check. |
| Voice models | They need scaled inputs, but the scaler was not saved. With raw inputs they call all 195 recordings Parkinson's. |
| Drawings | The MobileNet model answered "Unknown" for all 120 drawings tested, and the others did not separate the groups. |

## What changed

- New drawing and voice models, trained and tested with each person's samples kept together.
- Bad input, wrong image types and missing models show an error. Nothing falls back to "healthy".
- Explanations are exact: the parts shown add up to the model's score.
- A new MRI model accepts a picture of one brain slice or a full scan. It is experimental and often wrong.

## Results

Cross-validation split by person, average of 20 repeats:

| Model | People (healthy / Parkinson's) | Sensitivity | Specificity | AUC |
|---|---|---|---|---|
| Spiral | 13 / 15 | 71% | 87% | 0.86 |
| Wave | 13 / 15 | 75% | 86% | 0.86 |
| Voice | 8 / 24 | 75% | 56% | 0.78 |

The models in the app, on held-back people:

| Model | Parkinson's found | Healthy cleared |
|---|---|---|
| Spiral | 14 of 18 | 9 of 9 |
| Wave | 12 of 18 | 9 of 9 |
| Voice | 29 of 36 | 2 of 12 |

The model types were chosen by comparing a few options on the same data, so the cross-validation figures may be slightly
high. The datasets are small, and the voice model gives many false alarms.

## MRI model (experimental)

Full scans use three views combined: grey matter, scan brightness and MobileNet picture features. Single pictures use the picture
features alone. Both were trained on 75 people and tested on 25 others.

| Input | Cross-validated AUC | Sensitivity | Specificity | Held-back: found | Held-back: cleared |
|---|---|---|---|---|---|
| Full scan | 0.69 (95% interval 0.57 to 0.78) | 64% | 62% | 9 of 15 | 8 of 10 |
| One picture | 0.57 | 64% | 44% | 9 of 15 | 6 of 10 |

- The combination was chosen from ten options, and its cut-off set, using the 75 training people. The 25 had already been used to
  test earlier models, so treat these figures as slightly hopeful.
- Trained at one hospital and tested at the other, the AUC was 0.47 and 0.67, so it may fail on scans from elsewhere.
- Scores from 45% to 55% are shown as "Unclear". The table counts them by the 50% cut-off.
- Removing the skull from single pictures was tried and did not help.

### Third hospital

The model was then tested, unchanged, on 28 people from a hospital it had never seen (OpenNeuro ds001354, 1.5 T scanner).

| Input | AUC | Found | Cleared |
|---|---|---|---|
| Full scan | 0.61 (95% interval 0.39 to 0.81) | 9 of 14 | 5 of 14 |
| One picture | 0.66 | 10 of 14 | 3 of 14 |

Retraining with these people did not meet the rule set beforehand: AUC on the first two hospitals went from 0.68 to 0.67, and over
all three from 0.64 to 0.65. The app keeps the original model.

## Earlier whole-brain MRI test

T1 scans from OpenNeuro ds000245 (A) and ds005892 (B), 37 healthy people and 61 with Parkinson's. Two of the 100 scans were
left out because the skull could not be removed. The pass mark in `training/mri/PLAN.md` was written before training. The
figures are AUC, where 0.50 is guessing.

| Model | New people, both hospitals | Train A, test B | Train B, test A |
|---|---|---|---|
| Grey matter (planned) | 0.57 | 0.40 | 0.39 |
| Scan brightness (extra) | 0.72 | 0.50 | 0.60 |
| Age and sex only | 0.53 | 0.34 | 0.38 |
| Pass mark | 0.65 | 0.60 | 0.60 |

The planned model failed (95% interval 0.49 to 0.69, permutation p = 0.10), so the app does not use it. The extra
model did better on new people from the same hospitals, but it cleared only 41% of healthy people and did not carry over
from A to B. Code and results are in `training/mri`. The app does not need that folder to run.

## Retrain and test

Training also needs `scikit-learn`, `torch`, `torchvision` and `onnx`.

```
python training/train.py path/to/parkinsons.data path/to/drawings
python -m pytest tests
```

## Data

- Drawings: Zham et al. (2017), *Frontiers in Neurology* 8:435, via
  [Kaggle](https://www.kaggle.com/datasets/kmader/parkinsons-drawings), CC BY-NC-ND 4.0. `samples/` holds unmodified copies
  of a few images, for non-commercial use.
- MRI: OpenNeuro [ds000245](https://openneuro.org/datasets/ds000245) and
  [ds005892](https://openneuro.org/datasets/ds005892), CC0. `samples/mri` holds single slices and processed values from six people.
  Third-hospital test: Tessa et al., [ds001354](https://openneuro.org/datasets/ds001354), CC BY 4.0, not included here.
- Voice: Little et al. (2007), [UCI Parkinsons](https://archive.ics.uci.edu/dataset/174/parkinsons), CC BY 4.0.

## Deploy on Streamlit

Sign in at https://share.streamlit.io, choose **Create app**, then pick this repository, branch `main` and file `app.py`. Under
**Advanced settings**, choose Python 3.12. Streamlit installs everything in `requirements.txt`.
