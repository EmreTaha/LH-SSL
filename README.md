# LH-SSL

Code for *Longitudinal SSL in Hyperbolic Space Learns Disease Progression*.

Longitudinal Hyperbolic SSL (LH-SSL) learns longitudinal representations in Lorentz hyperbolic space. For visit pairs
from the same patient at different times, it combines a hyperbolic contrastive objective with a temporal entailment
loss where earlier visits encapsulate the later ones, and a stop-gradient on the half-aperture prevents the radius
collapse. The radius of a scan, a single label-free number, is then used as a covariate for the risk of conversion.

This repository contains the brain MRI experiments: end-to-end pretraining of a 3D ViT on ADNI, and MCI to AD
conversion on ADNI and AIBL.

## Installation

Python 3.11:

```console
pip install -r requirements.txt
```

## Data preparation

The T1 scans are bias-field corrected, skull stripped and rigidly registered to the 1 mm MNI template with
[turboprep](https://github.com/LemuelPuglisi/turboprep). Each dataset is a CSV with one row per scan:

| column | |
|---|---|
| `Subject` | subject ID |
| `Earliest` | scan date (dd/mm/yyyy) |
| `age_bin` | age difference to the subject's first scan, in half-year bins |
| `split` | `train`, `valid` or `test` |
| `diagnosis` | 1 CN, 2 MCI, 3 AD |
| `normalized_path` | path to the preprocessed scan |
| `1y`, `3y` | 1 if the subject converts to AD within 1 / 3 years of the scan |

The AIBL table has `earliest` (mm/dd/yyyy) instead of `Earliest`, `diagnosis` as CN / MCI / AD, and no `age_bin` or
`split`.

## Pretraining

All pairs of visits of the training-split subjects with at least four scans:

```console
# LH-SSL
python train.py --table /path/to/adni.csv --save_dir ./run

# LH-SSL without the margin loss
python train.py --table /path/to/adni.csv --save_dir ./run --margin_weight 0

# MERU (no stop-gradient on the half-aperture, no margin loss)
python train.py --table /path/to/adni.csv --save_dir ./run --no-sg --margin_weight 0
```

## Evaluation

The radius of every scan is the covariate of a start–stop Cox model fitted on the ADNI training split. Harrell's C,
Uno's AUC, ROC-AUC and PR-AUC are reported on the ADNI test split and on AIBL, with 95% bootstrap intervals.

```console
python extract.py --table /path/to/adni.csv --checkpoint ./run/epoch_400.tar --out_dir ./run
python extract.py --table /path/to/aibl.csv --dataset aibl --checkpoint ./run/epoch_400.tar --out_dir ./run
python evaluate.py --feats ./run/adni_feats_epoch_400.npz
```

## Acknowledgements

The Lorentz operations and the entailment loss are adapted from [MERU](https://github.com/facebookresearch/meru).
