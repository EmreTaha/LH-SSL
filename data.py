"""ADNI / AIBL tables, scans (turboprep output, 182 x 218 x 182 at 1 mm), visit pairs and transforms."""
from itertools import combinations

import monai.transforms as mt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from monai.data import CacheDataset
from torch.utils.data import Dataset

SHAPE = (182, 218, 182)


def read_table(path):
    """Rows with a normalized_path, in table order."""
    df = pd.read_csv(path)
    return df[df['normalized_path'].notna()].reset_index(drop=True)


class Scans(Dataset):
    """One NIfTI volume per path, LPS orientation."""
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = sitk.DICOMOrient(sitk.ReadImage(self.paths[i], imageIO='NiftiImageIO'), 'LPS')
        return {'image': sitk.GetArrayFromImage(img).astype(np.float64)}


def time_ordered_pairs(table, min_visits=4, max_gap=40):
    """All (earlier, later) visit pairs of the subjects with >= min_visits scans."""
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
    """Visit pairs; the scans are cached in memory."""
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
    """Brain crop, 1st-99th percentile clip, rescale to [0, 1], random flip and crop, pad / crop to 128^3."""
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
    """train_transform without the random flip and crop."""
    return train_transform(p_flip=0.0, crop_scale=(1.0, 1.0))
