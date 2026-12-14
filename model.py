"""3D ViT-B/16 for 128^3 volumes. The CLS token after the final LayerNorm is projected linearly to a tangent vector at
the origin of the Lorentz model (as in MERU, github.com/facebookresearch/meru); the loss maps it onto the hyperboloid.
"""
from functools import partial

import numpy as np
import torch
from timm.models.vision_transformer import Block
from torch import nn


def torch_setup(seed=3407):
    """Seed, deterministic cuDNN, and full float32 matmuls / convolutions (TF32 off)."""
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def sincos_1d(dim, pos):
    omega = np.arange(dim // 2, dtype=float)
    omega /= dim / 2.
    omega = 1. / 10000 ** omega
    out = np.einsum('m,d->md', pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def sincos_3d(dim, grid_shape):
    """Fixed sine-cosine position embedding [1 + N, dim]: a third of dim per axis, zeros for the CLS token."""
    h, w, d = grid_shape
    grid = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float), np.arange(d, dtype=float))
    grid = np.stack(grid, axis=0).reshape([3, 1, h, w, d])
    emb = np.concatenate([sincos_1d(dim // 3, grid[i]) for i in range(3)], axis=1)
    return np.concatenate([np.zeros([1, dim]), emb], axis=0)


class PatchEmbed3D(nn.Module):
    def __init__(self, img_size, patch_size, in_chans, embed_dim):
        super().__init__()
        self.num_patches = int(np.prod([i // p for i, p in zip(img_size, patch_size)]))
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)      # [B, C, D, H, W] -> [B, N, C]


def _init_module(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, nn.Conv3d):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class MERUViT3D(nn.Module):
    def __init__(self, img_size=(128, 128, 128), patch_size=(16, 16, 16), in_chans=1, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4.0, proj_dim=768, curv=1.0):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = PatchEmbed3D(img_size, patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, embed_dim), requires_grad=False)
        self.grid_shape = tuple(i // p for i, p in zip(img_size, patch_size))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
                                     for _ in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.proj = nn.Linear(embed_dim, proj_dim, bias=False)
        # curvature k = exp(curv), fixed. visual_alpha is not used (the final LayerNorm's weight, initialised to
        # embed_dim^-0.5, sets the output scale); it is kept so the published checkpoints load with strict=True.
        self.register_buffer('curv', torch.tensor(curv).log())
        self.register_buffer('visual_alpha', torch.tensor(embed_dim ** -0.5).log())
        self.logit_scale = nn.Parameter(torch.tensor(1 / 0.07).log())     # contrastive temperature = 1 / exp(.)
        self._init_weights(embed_dim)

    def _init_weights(self, embed_dim):
        """MAE / MERU initialisation. The order of the random draws is that of the paper's runs, so a seed gives the
        same initial weights (the Xavier draw on the patch projection is replaced by its truncated normal below)."""
        pe = sincos_3d(self.pos_embed.shape[-1], self.grid_shape)
        self.pos_embed.data.copy_(torch.from_numpy(pe).float().unsqueeze(0))
        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        self.apply(_init_module)
        nn.init.normal_(self.cls_token, std=.02)
        nn.init.normal_(self.proj.weight, std=self.proj.weight.shape[1] ** -0.5)
        nn.init.constant_(self.norm.weight, embed_dim ** -0.5)

    def forward_encoder(self, x, x_future):
        """Volumes [B, 1, 128, 128, 128] -> tangent vectors at the origin [B, proj_dim], for both inputs."""
        x = self.patch_embed(x)
        x_future = self.patch_embed(x_future)
        x = x + self.pos_embed[:, 1:, :]
        x_future = x_future + self.pos_embed[:, 1:, :]
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x_future = torch.cat((cls_tokens, x_future), dim=1)
        for blk in self.blocks:
            x = blk(x)
            x_future = blk(x_future)
        x = self.norm(x)
        x_future = self.norm(x_future)
        return self.proj(x[:, 0]), self.proj(x_future[:, 0])

    def forward(self, imgs, imgs_future):
        self.logit_scale.data = torch.clamp(self.logit_scale.data, max=4.6052)     # logit scale <= 100
        return self.forward_encoder(imgs, imgs_future)
