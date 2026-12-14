"""Pretraining on the ADNI train split: every date-ordered pair of scans of each subject with >= 4 scans, loss of
loss.py (contrastive + 0.2 entailment cone with the aperture detached + 1.0 hinge margin 0.1 on radius growth).
The defaults are the paper's: AdamW, batch 128, 20 warmup epochs then cosine decay over a 400-epoch schedule,
stopped after epoch 110. Saves <save_dir>/epoch_<N>.tar every 50 epochs and at the stop.

  python train.py --data_dir <data> --save_dir <run>
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from monai.data import DataLoader
from monai.data.utils import set_rnd
from timm.optim import create_optimizer_v2
from torch.optim import lr_scheduler

from data import PairDataset, read_table, train_transform
from lorentz import Lorentzv2
from loss import HyperbolicPairLoss
from model import MERUViT3D, torch_setup

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', required=True, help='folder holding brlp/final.csv')
parser.add_argument('--save_dir', required=True)
parser.add_argument('--epochs', type=int, default=400, help='length of the learning-rate schedule')
parser.add_argument('--stop_epoch', type=int, default=110, help='stop after this epoch, schedule unchanged')
parser.add_argument('--warmup_epochs', type=int, default=20)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=3e-4)
parser.add_argument('--wd', type=float, default=0.01)
parser.add_argument('--grad_clip', type=float, default=3.0, help='max gradient norm, 0 = no clipping')
parser.add_argument('--p_flip', type=float, default=0.5)
parser.add_argument('--entail_weight', type=float, default=0.2)
parser.add_argument('--margin', type=float, default=0.1)
parser.add_argument('--margin_weight', type=float, default=1.0)
parser.add_argument('--cache_rate', type=float, default=1.0, help='share of the scans kept in memory')
parser.add_argument('--num_workers', type=int, default=6)
parser.add_argument('--seed', type=int, default=3407)


def worker_init_fn_new(worker_id):
    """A high-entropy seed per DataLoader worker (worker id and DDP rank mixed in) for python, numpy, torch and the
    MONAI random transforms, which draw from their own RNGs."""
    rank = int(os.environ.get('RANK', 0)) + 1
    seed = (int.from_bytes(os.urandom(8), 'big') ^ (worker_id + rank * 1000003) ^ time.time_ns()) % (2 ** 32 - 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_rnd(torch.utils.data.get_worker_info().dataset, seed=seed)


def main():
    args = parser.parse_args()
    torch_setup(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=1)
    device = torch.device('cuda')

    table = read_table(args.data_dir, 'adni')
    table = table[table['split'] == 'train'].reset_index(drop=True)
    pairs = PairDataset(table, train_transform(args.p_flip), min_visits=4, cache_rate=args.cache_rate)
    loader = DataLoader(pairs, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, worker_init_fn=worker_init_fn_new)
    n_sub = len({table['Subject'][a] for a, _ in pairs.pairs})
    print(f'{len(pairs)} pairs of {n_sub} subjects, {len(loader)} iterations per epoch')

    model = MERUViT3D().to(device)
    manifold = Lorentzv2(k=torch.tensor(1.0).double())
    manifold.eps = 1e-10
    manifold.cuda()
    criterion = HyperbolicPairLoss(manifold, args.entail_weight, args.margin, args.margin_weight)
    # bias, LayerNorm and other 1-d / 0-d parameters without weight decay
    optimizer = create_optimizer_v2(model, opt='adamw', lr=args.lr, weight_decay=args.wd, filter_bias_and_bn=True,
                                    betas=(0.9, 0.95))
    steps = len(loader)
    scheduler = lr_scheduler.LambdaLR(optimizer, lambda it: (it + 1) / (args.warmup_epochs * steps))

    for epoch in range(args.stop_epoch):
        model.train()
        t0 = time.time()
        sums = np.zeros(6)       # loss, contrastive, entailment, margin, radius mean, radius std
        for batch in loader:
            optimizer.zero_grad()
            z1, z2 = model(batch['image'].as_tensor().to(device), batch['image_1'].as_tensor().to(device))
            loss, terms, r_s = criterion(z1, z2, model.logit_scale.exp(), model.curv.exp())
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            sums += [loss.item(), *(t.item() for t in terms), r_s[1].item(), r_s[2].item()]
        if epoch + 1 == args.warmup_epochs:
            scheduler = lr_scheduler.CosineAnnealingLR(optimizer, (args.epochs - args.warmup_epochs) * steps,
                                                       eta_min=args.lr * 1e-4)
        m = sums / steps
        print(f'epoch {epoch + 1}: loss {m[0]:.4f}  contrastive {m[1]:.4f}  entailment {m[2]:.4f}  '
              f'margin {m[3]:.4f}  logit scale {model.logit_scale.exp().item():.2f}  '
              f'radius {m[4]:.3f} (std {m[5]:.3f})  lr {scheduler.get_last_lr()[0]:.2e}  {time.time() - t0:.0f} s',
              flush=True)
        if (epoch + 1) % 50 == 0 or epoch + 1 == args.stop_epoch:
            torch.save({'model': model.state_dict(), 'epoch': epoch + 1},
                       os.path.join(args.save_dir, f'epoch_{epoch + 1:03}.tar'))


if __name__ == '__main__':
    main()
