# LH-SSL

Pretraining of a 3D ViT on longitudinal T1 MRI (ADNI) in the Lorentz model of hyperbolic space, and evaluation of
the distance of each scan's embedding to the origin (its radius) as a predictor of conversion from mild cognitive
impairment (MCI) to Alzheimer's disease (AD), on the ADNI test split and on AIBL.

## Method

- **Encoder** (`model.py`): 3D ViT-B/16 on 128³ volumes. The CLS token, after the final LayerNorm, is projected
  linearly to a 768-d vector, read as a tangent vector at the origin *o* of the Lorentz model (curvature −1) and
  mapped onto it with the exponential map (`lorentz.py`).
- **Pairs**: every pair (earlier scan *x*, later scan *y*) of the same subject, ordered by scan date, over the ADNI
  train-split subjects with at least four scans.
- **Loss** (`loss.py`, float64): contrastive + 0.2 · entailment + 1.0 · margin
  - contrastive: symmetric InfoNCE over the batch on the logits −d(*x*ᵢ, *y*ⱼ) times a learned scale (at most 100),
    as in MERU;
  - entailment: *y* inside the entailment cone of *x*, relu(exterior angle at *x* − half aperture of the cone at
    *x*); the half aperture is detached (stop-gradient);
  - margin: relu(0.1 − (r(*y*) − r(*x*))), r = d(*o*, ·).
- **Readout**: the radius r of a scan.

## Data

`--data_dir` holds two tables, one row per scan; rows without a `normalized_path` are skipped.

- `brlp/final.csv` (ADNI): `Subject`; `Earliest` (scan date, dd/mm/yyyy); `age_bin` (age difference to the
  subject's first scan, in half-year bins; pairs more than 40 bins apart are left out); `split` (train / valid / test;
  valid is not used); `diagnosis` (1 CN, 2 MCI, 3 AD); `normalized_path`; `1y`, `3y` (conversion to AD within
  1 / 3 years of the scan; empty = no label).
- `AIBL/final.csv`: `Subject`; `earliest` (scan date, mm/dd/yyyy); `diagnosis` (CN / MCI / AD); `normalized_path`;
  `1y`, `3y`.

The scans are the `normalized.nii.gz` output of the BrLP preprocessing (182 × 218 × 182 voxels at 1 mm).

## Usage

Python 3.11; `requirements.txt` pins the versions the code was run with (torch 2.7.0, CUDA 12.8 build).

```bash
pip install -r requirements.txt
python train.py   --data_dir <data> --save_dir <run>
python extract.py --data_dir <data> --checkpoint <run>/epoch_110.tar --out_dir <run>
python extract.py --data_dir <data> --checkpoint <run>/epoch_110.tar --out_dir <run> --dataset aibl
python evaluate.py --feats <run>/adni_feats_epoch_110.npz
```

**train.py** — AdamW (lr 3·10⁻⁴, betas 0.9 / 0.95, weight decay 0.01, none on biases, LayerNorm and scalar
parameters), batch 128, gradient-norm clip 3, 20 warmup epochs then cosine decay over a 400-epoch schedule, stopped
after epoch 110 (`--stop_epoch`). Each scan is cropped to the brain (positive voxels, margin 10), clamped to its
1st–99th intensity percentile and rescaled to [0, 1] (kept in memory, `--cache_rate`); then flipped left-right
(p = 0.5), cropped to a box of random size (per axis 90–100 % of 182 / 218 / 182 voxels, at most the brain box) at a
random position, and padded with the minimum / centre-cropped to 128³. `--seed` sets the torch seed (initial
weights, order of the pairs); the augmentations use a fresh seed in every DataLoader worker and epoch
(`worker_init_fn_new` in `train.py`).

**extract.py** — the radius (and the 768-d vector) of every scan, with the deterministic version of the training
transform, written to `<out_dir>/<dataset>_feats_<checkpoint>.npz`.

**evaluate.py** — MCI → AD: subjects with an MCI scan; time 0 = the first MCI scan; event = the first AD scan after
it, censored at the last scan otherwise. Every Cox model is fitted on the ADNI train split; intervals are the
2.5–97.5 % range over 200 bootstrap resamples of the evaluated subjects.

| metric | computed on | ADNI test | AIBL |
|---|---|---|---|
| Harrell's C | first MCI scan per subject, Cox model on the radius | conversion during follow-up | conversion during follow-up |
| Uno's AUC | first MCI scan, start-stop Cox model | window 1 year | window 3 years (no conversion within 1 year of the first MCI scan) |
| ROC-AUC, PR-AUC | every scan that starts a follow-up interval (first MCI scan up to the scan before the AD scan, or before the last scan), start-stop Cox risk | label `1y` | label `3y` |
# LH-SSL
