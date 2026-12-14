"""Lorentz model with curvature -k and origin o (as in MERU). Inputs are float64."""
import math

import torch
from geoopt.manifolds.lorentz import Lorentz


class Lorentzv2(Lorentz):
    def __init__(self, **kwargs):
        super(Lorentzv2, self).__init__(**kwargs)
        self.eps = 1e-8

    def set_k(self, k):
        """Set k without breaking its autograd graph (geoopt stores k as an nn.Parameter)."""
        self._parameters.pop('k', None)
        self.k = k

    def expmap0(self, x, k=None):
        """Tangent vectors at the origin [B, D] -> points on the hyperboloid [B, D + 1]."""
        if k is None:
            k = self.k
        rc_xnorm = (k ** 0.5) * torch.sqrt(torch.sum(x * x, dim=-1).unsqueeze(-1))
        sinh_input = torch.clamp(rc_xnorm, min=self.eps, max=math.asinh(2 ** 15))
        spatial = torch.sinh(sinh_input) * x / rc_xnorm
        x_lorentz = torch.cat([torch.sqrt((spatial.norm(dim=-1, keepdim=True) ** 2 + 1 / k)), spatial], dim=1)
        return x_lorentz

    def origin(self, *shape):
        x = torch.zeros(*shape, dtype=self.k.dtype, device=self.k.device)
        x[..., 0] = 1 / (self.k).sqrt()
        return x

    def inner(self, x, y, pairwise=True):
        """Lorentzian inner product; [B, B] if pairwise, else [B, 1]."""
        x_time = x[:, 0:1]
        y_time = y[:, 0:1]
        if pairwise:
            xyl = x[:, 1:] @ y[:, 1:].T - x_time @ y_time.T
        else:
            xyl = (x[:, 1:] * y[:, 1:]).sum(dim=-1, keepdim=True) - x_time * y_time
        return xyl

    def dist(self, x, y, k=None, pairwise=True):
        """Geodesic distance; [B, B] if pairwise, else [B, 1]."""
        if k is None:
            k = self.k
        inner_prod = -k * self.inner(x, y, pairwise=pairwise)
        acosh_min = 1 + max(self.eps, torch.finfo(inner_prod.dtype).eps)   # 1 + eps must be representable in the dtype
        dist = torch.acosh(torch.clamp(inner_prod, min=acosh_min)) / (k ** 0.5)
        return dist

    @torch.inference_mode()
    def check_r(self, x):
        """log(B) / sqrt(k), and mean and std of the radius r(x) = d(o, x) (for logging)."""
        r_max = (1 / torch.sqrt(self.k)) * torch.log(torch.tensor(x.shape[0]))
        r = self.dist(self.origin(x.shape), x)
        r_avg = torch.mean(torch.diagonal(r))
        r_std = torch.std(torch.diagonal(r))
        return (r_max, r_avg, r_std)
