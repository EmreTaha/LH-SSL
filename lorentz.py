"""Lorentz model of hyperbolic space with curvature -k (adapted from MERU, github.com/facebookresearch/meru).

A point is a (time, space) vector x with -x_0^2 + |x_space|^2 = -1/k; the origin is (1/sqrt(k), 0, ..., 0).
Inputs are float64; k is a 0-dim float64 tensor.
"""
import math

import torch
from geoopt.manifolds.lorentz import Lorentz


class Lorentzv2(Lorentz):
    def __init__(self, **kwargs):
        super(Lorentzv2, self).__init__(**kwargs)
        self.eps = 1e-8

    def set_k(self, k):
        """Set the curvature KEEPING the autograd graph.

        geoopt registers `k` as an nn.Parameter, so `self.k.data = ...` writes the values in place and drops the
        graph. Dropping `k` out of `_parameters` once makes it an ordinary attribute, so assigning the live
        `exp(curv)` tensor keeps every manifold op differentiable w.r.t. curvature.
        """
        self._parameters.pop('k', None)
        self.k = k

    def expmap0(self, x, k=None):
        """Exponential map at the origin: tangent vectors x [B, D] (space part) -> points [B, D + 1]. From MERU."""
        if k is None:
            k = self.k
        rc_xnorm = (k ** 0.5) * torch.sqrt(torch.sum(x * x, dim=-1).unsqueeze(-1))
        sinh_input = torch.clamp(rc_xnorm, min=self.eps, max=math.asinh(2 ** 15))
        spatial = torch.sinh(sinh_input) * x / rc_xnorm
        x_lorentz = torch.cat([torch.sqrt((spatial.norm(dim=-1, keepdim=True) ** 2 + 1 / k)), spatial], dim=1)
        return x_lorentz

    def origin(self, *shape):
        """The origin of the Lorentz manifold, repeated to shape."""
        x = torch.zeros(*shape, dtype=self.k.dtype, device=self.k.device)
        x[..., 0] = 1 / (self.k).sqrt()
        return x

    def inner(self, x, y, pairwise=True):
        """Lorentzian inner products: [B, B] over all pairs if pairwise, else [B, 1] row by row. From MERU."""
        x_time = x[:, 0:1]
        y_time = y[:, 0:1]
        if pairwise:
            xyl = x[:, 1:] @ y[:, 1:].T - x_time @ y_time.T
        else:
            xyl = (x[:, 1:] * y[:, 1:]).sum(dim=-1, keepdim=True) - x_time * y_time
        return xyl

    def dist(self, x, y, k=None, pairwise=True):
        """Geodesic distances: [B, B] over all pairs if pairwise, else [B, 1] row by row. From MERU."""
        if k is None:
            k = self.k
        inner_prod = -k * self.inner(x, y, pairwise=pairwise)
        acosh_min = 1 + max(self.eps, torch.finfo(inner_prod.dtype).eps)   # 1 + eps representable in the dtype
        dist = torch.acosh(torch.clamp(inner_prod, min=acosh_min)) / (k ** 0.5)
        return dist

    @torch.inference_mode()
    def check_r(self, x):
        """(log(B) / sqrt(k), the radius beyond which the distances of a batch of B saturate; mean and std of the
        distance of the points x to the origin)."""
        r_max = (1 / torch.sqrt(self.k)) * torch.log(torch.tensor(x.shape[0]))
        r = self.dist(self.origin(x.shape), x)
        r_avg = torch.mean(torch.diagonal(r))
        r_std = torch.std(torch.diagonal(r))
        return (r_max, r_avg, r_std)
