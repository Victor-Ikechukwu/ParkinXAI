# MRI model: analysis plan (written before any model was trained)

Data: OpenNeuro ds000245 (15 healthy, 30 Parkinson's) and ds005892 (22 healthy, 33 Parkinson's), T1w, one scan per person.

Primary model (one only): bias-corrected T1, registered to MNI152, tissue-segmented, smoothed grey-matter map inside the
brain mask, centred and scaled per training fold, L2 logistic regression with balanced class weights. C is chosen by
inner cross-validation on training people only.

Primary test: 5-fold cross-validation, stratified by dataset and group, repeated 20 times. AUC is computed within each
dataset and averaged, so a difference between scanners cannot help the score.

The MRI tab is switched on only if ALL of these hold for the primary model:
1. Within-dataset cross-validated AUC is at least 0.65 and its 95% bootstrap interval (over people) stays above 0.50.
2. Permutation test (labels shuffled within dataset), p < 0.05.
3. Train on one dataset, test on the other: AUC at least 0.60 in BOTH directions.
4. AUC is higher than a model given only age and sex.

Secondary models are reported for information and cannot switch the tab on.
Registration failures are judged by eye and by overlap with the template, without looking at predictions.

## Exclusions (decided by eye before any model was trained, 2026-12-27 18:16:30)
MJF036 and ODN07: skull still attached after preprocessing. 98 people remain.

## Adding ds001354 (written before its scans were prepared or scored)
14 healthy, 14 early Parkinson's, one 1.5 T scanner.
1. Score all 28 with the current model, unchanged: the first test on a hospital it has never seen.
2. Retrain with the same recipe (three views, C=1, cut-off from training folds). Split the 28 as before: 75% training, 25% held back, seed 0.
   The earlier 25 held-back people stay held back.
3. Use the retrained model only if its cross-validated AUC on the original two hospitals is not lower than the current recipe's,
   and AUC over all three hospitals is higher than without the new people.
