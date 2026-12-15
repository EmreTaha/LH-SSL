"""LH-SSL loss on visit pairs: L_NCE + 0.2 L_ent + L_margin, sg = stop-gradient on the half-aperture (float64).
sg=False and margin_weight=0 give the MERU loss."""
import torch
import torch.nn.functional as F
from torch import nn


class HyperbolicPairLoss(nn.Module):
    def __init__(self, manifold, entail_weight=0.2, margin=0.1, margin_weight=1.0, sg=True):
        super().__init__()
        self.manifold = manifold
        self.entail_weight = entail_weight
        self.margin = margin
        self.margin_weight = margin_weight
        self.sg = sg

    def oxy_angle(self, x, y):
        """Exterior angle at x of the triangle (o, x, y)."""
        x_time = x[:, 0]
        y_time = y[:, 0]
        c_xyl = self.manifold.k * (torch.sum(x[:, 1:] * y[:, 1:], dim=-1) - x_time * y_time)
        acos_numer = y_time + c_xyl * x_time
        acos_denom = torch.sqrt(torch.clamp(c_xyl ** 2 - 1, min=self.manifold.eps))
        acos_input = acos_numer / (torch.norm(x[:, 1:], dim=-1) * acos_denom + self.manifold.eps)
        return torch.acos(torch.clamp(acos_input, min=-1 + 1e-7, max=1 - 1e-7))

    def half_aperture(self, x, min_radius=0.1):
        """Half-aperture of the entailment cone at x."""
        asin_input = 2 * min_radius / (torch.norm(x[:, 1:], dim=-1) * self.manifold.k ** 0.5 + self.manifold.eps)
        return torch.asin(torch.clamp(asin_input, min=-1 + self.manifold.eps, max=1 - self.manifold.eps))

    def forward(self, x, x_future, logit_scale, curv):
        """x, x_future: tangent vectors of the earlier and later visits."""
        x = x.double()
        x_future = x_future.double()
        self.manifold.set_k(curv.double())
        x_lorentz = self.manifold.expmap0(x)
        x_future_lorentz = self.manifold.expmap0(x_future)

        # contrastive loss: InfoNCE with the negative geodesic distance as similarity
        x_logits = -self.manifold.dist(x_lorentz, x_future_lorentz)
        labels = torch.arange(x.shape[0], device=x.device)
        contrastive_loss = (F.cross_entropy(x_logits * logit_scale, labels) +
                            F.cross_entropy(x_logits.t() * logit_scale, labels)) / 2

        # entailment loss; without sg, the half-aperture pulls x toward the origin (radius collapse)
        angles = self.oxy_angle(x_lorentz, x_future_lorentz)
        half_apertures = self.half_aperture(x_lorentz)
        if self.sg:
            half_apertures = half_apertures.detach()
        entailment_loss = F.relu(angles - half_apertures).mean()

        # margin loss: the later visit at least `margin` further from the origin
        margin = torch.as_tensor(self.margin, dtype=x.dtype, device=x.device)
        origin = self.manifold.origin(x_lorentz.shape)
        x_to_origin = self.manifold.dist(x_lorentz, origin, pairwise=False)
        x_future_to_origin = self.manifold.dist(x_future_lorentz, origin, pairwise=False)
        margin_loss = F.relu(margin - (x_future_to_origin - x_to_origin)).mean()

        total_loss = contrastive_loss + self.entail_weight * entailment_loss + self.margin_weight * margin_loss
        r_s = self.manifold.check_r(x_lorentz)
        return (total_loss, (contrastive_loss.detach(), entailment_loss.detach(), margin_loss.detach()),
                (r_s[0].detach(), r_s[1].detach(), r_s[2].detach()))
