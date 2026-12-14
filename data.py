"""Tables, scans, training pairs and image transforms.

Scans are the normalized.nii.gz output of the BrLP preprocessing (182 x 218 x 182 voxels at 1 mm).
"""
import os
from itertools import combinations

import monai.transforms as mt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from monai.data import CacheDataset
from torch.utils.data import Dataset

SHAPE = (182, 218, 182)


def read_table(data_dir, dataset='adni'):
    """Rows of <data_dir>/brlp/final.csv (adni) or <data_dir>/AIBL/final.csv (aibl) that have a normalized_path,
    in table order."""
    df = pd.read_csv(os.path.join(data_dir, {'adni': 'brlp', 'aibl': 'AIBL'}[dataset], 'final.csv'))
    return df[df['normalized_path'].notna()].reset_index(drop=True)


class Scans(Dataset):
    """One volume per path as {'image': float64 array}, LPS orientation."""
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = sitk.DICOMOrient(sitk.ReadImage(self.paths[i], imageIO='NiftiImageIO'), 'LPS')
        return {'image': sitk.GetArrayFromImage(img).astype(np.float64)}


def time_ordered_pairs(table, min_visits=4, max_gap=40):
    """(earlier row, later row) for every two scans of a subject with >= min_visits scans, ordered by scan date
    (Earliest, dd/mm/yyyy; same-day scans in table order), whose age_bin difference is within +-max_gap
    (age_bin in half-years)."""
    dates = pd.to_datetime(table['Earliest'], format='%d/%m/%Y')
    age = table['age_bin'].to_numpy()
    visits = {}
    for i, s in enumerate(table['Subject']):
        visits.setdefault(s, []).append(i)
    pairs = []
    for rows in visits.values():
        if len(rows) < min_visits:
            continue
        rows = sorted(rows, key=lambda i: dates[i])
        pairs += [(a, b) for a, b in combinations(rows, 2) if -max_gap <= age[b] - age[a] <= max_gap]
    return pairs


class PairDataset(Dataset):
    """The time-ordered pairs of `table` as {'image': earlier scan, 'image_1': later scan}. The deterministic start of
    the transform (up to its first random step) runs once per scan and is kept in memory, for a share cache_rate of
    the scans."""
    def __init__(self, table, transform, min_visits=4, cache_rate=1.0):
        self.pairs = time_ordered_pairs(table, min_visits)
        self.scans = CacheDataset(Scans(table['normalized_path']), transform, cache_rate=cache_rate)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        a, b = self.pairs[i]
        return {'image': self.scans[a]['image'], 'image_1': self.scans[b]['image']}


def clip_percentiles(d):
    """Clamp the image to its 1st-99th percentile."""
    lo = torch.tensor(np.percentile(d['image'], 1), dtype=torch.float32)
    hi = torch.tensor(np.percentile(d['image'], 99), dtype=torch.float32)
    d['image'] = torch.clamp(d['image'], lo, hi)
    return d


def train_transform(p_flip=0.5, crop_scale=(0.9, 1.0)):
    """Crop to the brain (positive voxels, margin 10), clamp to the 1st-99th percentile, rescale to [0, 1], flip
    left-right with probability p_flip, crop a box of random size (per axis between crop_scale[0] and crop_scale[1]
    times 182 / 218 / 182, at most the brain box) at a random position, then pad with the minimum / centre-crop to
    128^3."""
    lo = tuple(int(n * crop_scale[0]) for n in SHAPE)
    hi = tuple(int(n * crop_scale[1]) for n in SHAPE)
    return mt.Compose([
        mt.EnsureChannelFirstd(keys=['image'], channel_dim='no_channel'),
        mt.CropForegroundd(keys=['image'], source_key='image', margin=10),
        mt.Lambda(clip_percentiles),
        mt.ScaleIntensityd(keys='image', minv=0, maxv=1.0),
        mt.RandFlipd(keys=['image'], spatial_axis=2, prob=p_flip),
        mt.RandSpatialCropd(keys=['image'], roi_size=lo, max_roi_size=hi, random_size=True, random_center=True),
        mt.ResizeWithPadOrCropd(keys=['image'], spatial_size=(128, 128, 128), mode=['minimum']),
        mt.ToTensord(keys=['image'])])


def eval_transform():
    """train_transform without its random parts: no flip, the crop box at 100 % (the whole brain box)."""
    return train_transform(p_flip=0.0, crop_scale=(1.0, 1.0))
