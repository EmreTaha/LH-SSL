"""Radius r(x) = d(o, x) and embedding of every scan (ADNI, or AIBL with --dataset aibl) -> <dataset>_feats_*.npz."""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from monai.data import DataLoader, Dataset

from data import Scans, eval_transform, read_table
from lorentz import Lorentzv2
from model import MERUViT3D, torch_setup

parser = argparse.ArgumentParser()
parser.add_argument('--table', required=True, help='CSV of the scans (columns: README)')
parser.add_argument('--checkpoint', required=True, help='epoch_<N>.tar written by train.py')
parser.add_argument('--out_dir', required=True)
parser.add_argument('--dataset', default='adni', choices=['adni', 'aibl'])
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--num_workers', type=int, default=6)


def main():
    args = parser.parse_args()
    torch_setup()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    df = read_table(args.table)
    loader = DataLoader(Dataset(Scans(df['normalized_path']), eval_transform()), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers)
    model = MERUViT3D().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu')['model'], strict=True)
    model.eval()
    man = Lorentzv2(k=torch.exp(model.curv.detach()).cpu().double())
    man.eps = 1e-10
    man.to(device)

    Z, R = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch['image'].as_tensor().to(device)
            z, _ = model(x, x)
            zl = man.expmap0(z.double())
            Z.append(z.float().cpu().numpy())
            R.append(man.dist(zl, man.origin(zl.shape), pairwise=False).reshape(-1).cpu().numpy())
    Z, R = np.concatenate(Z), np.concatenate(R)

    num = lambda c: pd.to_numeric(df[c], errors='coerce').to_numpy(dtype=float)
    if args.dataset == 'adni':
        date, dx, split = df['Earliest'], num('diagnosis'), df['split']
    else:
        date = pd.to_datetime(df['earliest'], format='%m/%d/%Y', errors='coerce').dt.strftime('%d/%m/%Y')
        dx = df['diagnosis'].map({'CN': 1, 'MCI': 2, 'AD': 3}).to_numpy(dtype=float)
        split = pd.Series('aibl', index=df.index)
    os.makedirs(args.out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    out = os.path.join(args.out_dir, f'{args.dataset}_feats_{name}.npz')
    np.savez(out, subject=df['Subject'].to_numpy(dtype=str), date=date.to_numpy(dtype=str), diagnosis=dx,
             split=split.to_numpy(dtype=str), y1=num('1y'), y3=num('3y'), radius=R, z=Z)
    print(f'{len(df)} scans, radius min / mean / max {R.min():.4f} / {R.mean():.4f} / {R.max():.4f}; written {out}')


if __name__ == '__main__':
    main()
