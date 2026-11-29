# DeltaMS: finding new multiple sclerosis lesions between two MRI scans

Multiple sclerosis (MS) is followed with repeated brain MRI. A **new** lesion between two visits is a sign of
active disease and can change treatment, but spotting a few small new spots among dozens of old ones is slow
and error-prone, even for experts. This project builds and evaluates models that take a patient's baseline and
follow-up FLAIR scans and return the new lesions: a 3D mask, a list of lesions with a confidence for each, and
a yes/no answer per patient.

It uses the **MSSEG-2** data (MICCAI 2021 challenge) and the challenge's own scoring program, so the numbers
can be compared with the published ones.

A plain-language account of the data, the training and the questions asked, written for readers with a
physics background, is in [`docs/explainer.md`](docs/explainer.md).

**Status (November 2026): work in progress.** Code for data preparation, scoring, the classical baseline and
the nnU-Net baseline is here; results are added as experiments finish.

## Approach

- **Official scoring.** Every prediction is scored with the challenge's evaluation tool (Anima
  `animaSegPerfAnalyzer`, parameters as in the challenge evaluation document): lesion-level F1 (main score),
  Dice, false lesions on patients without new lesions, and patient-level yes/no accuracy.
- **Honest validation.** The challenge test set is not available, so models are compared with 5-fold
  cross-validation on the 40 training patients. Each fold holds out whole scanner models, so every fold is
  tested on at least one scanner model absent from its training folds. This only partly imitates the test set's
  unseen GE scanners: some held-out models are close relatives of training ones. These numbers are not directly
  comparable with the leaderboard; this is stated wherever they appear.
- **Pre-registration.** Each comparison (metric, split, seeds) is fixed before it is run, and every result is
  reported, including failed runs.
- **Baselines first.**
  1. A classical, non-learning floor: image subtraction, as used to find transients in astronomy (bias
     correction, intensity matching, a significance map of the difference image, thresholds tuned on the
     training folds only).
  2. nnU-Net v2, the standard self-configuring segmentation network. Every later model has to beat it.

## First results (cross-validation, 40 patients)

| Method | Lesion F1 | Dice | False lesions per lesion-free patient | Patient yes/no accuracy |
|---|---|---|---|---|
| Difference-imaging floor | 0.12 ± 0.04 | 0.20 ± 0.06 | 36 | 0.75 |
| nnU-Net v2 (3d_fullres, Dice loss without smoothing) | 0.65 ± 0.16 | 0.57 ± 0.11 | 0.0 | 0.90 |
| nnU-Net v2, residual encoder (ResEnc M), same loss | 0.56 ± 0.13 | 0.52 ± 0.11 | 0.0 | 0.88 |

Mean over held-out patients (29 with new lesions, 11 without); ± is the standard deviation of the 5 fold means.
Each row is a single training run per fold (nnU-Net training is not seeded); repeat runs are in progress to
measure the run-to-run scatter. For
reference, the best published test-set results are lesion F1 0.54 and Dice 0.51, but on 60 different patients
that include scanners absent from training, so the numbers above are **not** a leaderboard comparison. The
nnU-Net baseline makes no false detections on lesion-free patients. On patients with new lesions it both misses
lesions (four patients get no detection at all) and makes false ones (about one predicted lesion in four).

**The larger residual-encoder network did not do better.** Paired over the 29 patients with new lesions, its
lesion F1 is 0.09 lower (95% patient-bootstrap interval 0.01-0.20 lower), so by the rule fixed before training
it is dropped and the default network stays the baseline. The interval covers the scatter between patients
only, not between training runs (one run per fold each), and no sign of overfitting was found, so this is a
decision, not an explanation.

**Lesion confidences.** The highest voxel probability inside a predicted lesion is almost always close to 1,
so it is not a usable confidence: it says ~100% for every lesion while about three in four are real (judged by
the official scorer, lesion by lesion). A two-parameter correction (Platt scaling of the mean lesion
probability), fitted on each fold's other folds only, brings the Brier score from 0.26 to 0.15 and the
calibration error from 0.26 to 0.06. Most of this gain is getting the overall rate right: a constant equal to
the other folds' fraction of real lesions already scores 0.20. Beyond that, the correction separates real from
false lesions only modestly (AUC 0.77). Moving the probability threshold barely changes the results: missed lesions get probabilities near zero,
not just below the threshold.

**Finding so far:** with its default loss, nnU-Net learned to predict "no lesion" everywhere in every fold
after about 10-20 epochs and never recovered. A likely explanation, not proven: the soft Dice loss is computed
over the whole batch and has a small smoothing constant, which gives a perfect score to an empty prediction
on a batch with no lesion voxels; with a quarter of the patients lesion-free, such batches occur. The
built-in nnU-Net variant without smoothing trains normally.

## Repository layout

```
docs/
  explainer.md            the project explained for physicists: data, training, questions and answers
scripts/
  evaluate.py             official scoring with Anima (checks the grid, then scores)
  leaderboard.py          summary of the published per-patient challenge results
  inspect_data.py         per-patient checks: voxel sizes, lesion counts, scanners
  make_nnunet_dataset.py  nnU-Net dataset and the scanner-held-out 5-fold split
  floor.py, floor_cv.py   classical difference-imaging floor and its cross-validation
  train_folds.sh          trains nnU-Net folds on whichever GPUs are free
  score_nnunet_cv.py      scores the held-out predictions of a 5-fold nnU-Net run
  report_cv.py            summary: mean per patient, spread across folds
  compare_runs.py         paired comparison of two runs (bootstrap interval, pre-set decision rule)
  predict_heldout_probs.sh  re-predicts held-out folds, saving lesion probabilities
  analyse_confidence.py   threshold sweep and calibration of the raw lesion probabilities
  recalibrate.py          cross-fitted recalibration of lesion confidences
  trainers/deltams_trainers.py  trainer classes: repeat runs of the baseline, stronger augmentation (DA5)
  install_trainers.sh     links those classes into the installed nnU-Net so it can find them
  gpu_queue.sh            queue: starts the next training run whenever a GPU is free
  make_e3_dataset.py      dataset with brain-mask intensity normalisation and a difference channel
env.sh                    keeps every cache, model and temporary file inside the project folder
requirements.txt
```

## Reproducing

1. Request access to MSSEG-2 on [Shanoir](https://shanoir.irisa.fr) (OFSEP). The data are not included here
   and may not be redistributed.
2. Python 3.11 environment: install `torch` for your CUDA version, then `pip install -r requirements.txt`.
3. Anima 4.2 (Ubuntu build) from https://anima.irisa.fr, unpacked into `tools/anima/`.
4. Put the images in `data/msseg2/<patient>/` (`flair_time01_on_middle_space.nii.gz`,
   `flair_time02_on_middle_space.nii.gz`, `ground_truth.nii.gz`) and the scanner list exported from Shanoir in
   `data/raw/scanners.csv`, then:

```bash
source env.sh
python scripts/inspect_data.py
python scripts/make_nnunet_dataset.py
nnUNetv2_plan_and_preprocess -d 201 -c 3d_fullres
python scripts/floor_cv.py
scripts/train_folds.sh 3d_fullres nnUNetTrainerDiceCELoss_noSmooth nnUNetPlans "0 1 2 3 4"
python scripts/score_nnunet_cv.py --trainer nnUNetTrainerDiceCELoss_noSmooth --name E1b
python scripts/report_cv.py --scores results/E1b/heldout_scores.csv --pred "{pred_path}"
scripts/predict_heldout_probs.sh nnUNetTrainerDiceCELoss_noSmooth nnUNetPlans results/E1b/probs 0
cd scripts && python analyse_confidence.py --probs ../results/E1b/probs \
    --trainer nnUNetTrainerDiceCELoss_noSmooth --name E1b
python recalibrate.py --probs ../results/E1b/probs --name E1b
```

Repeat runs and the brain-normalised dataset with a difference channel (experiments in progress; brain masks
from HD-BET, `hd-bet -i <dir of FLAIR scans> -o data/derived/hdbet_out --disable_tta --save_bet_mask --no_bet_image`):

```bash
scripts/install_trainers.sh
python scripts/make_e3_dataset.py
nnUNetv2_plan_and_preprocess -d 202 -c 3d_fullres
# results/queue/jobs.txt: one run per line, "DATASET CONFIG FOLD TRAINER PLANS", e.g.
#   201 3d_fullres 0 nnUNetTrainerDiceCELoss_noSmooth_rep2 nnUNetPlans
#   202 3d_fullres 0 nnUNetTrainerDA5_DiceCELoss_noSmooth_rep1 nnUNetPlans
scripts/gpu_queue.sh results/queue "0 1 2 3 4"
```

## Data use

Only code and group-level results are published here: no images, masks, per-patient numbers or trained
weights, as required by the data-use agreement.

## Licence

The code is released under the MIT licence (see `LICENSE`). The MSSEG-2 data are not covered by it and remain
under the OFSEP data-use agreement.

## Acknowledgements

This work was carried out in collaboration with The Observatoire Français de la Sclérose en Plaques (OFSEP),
who is supported by a grant provided by the French State and handled by the "Agence Nationale de la
Recherche," within the framework of the "Investments for the Future" program, under the reference
ANR-10-COHO-002, by the Eugène Devic EDMUS Foundation against multiple sclerosis and by the ARSEP Foundation.

Scoring uses the Anima toolbox (Empenn team, Inria / IRISA). The comparison figures come from the organisers'
published per-patient challenge results (Zenodo, doi:10.5281/zenodo.5775523, CC-BY-4.0).
