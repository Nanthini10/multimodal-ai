"""Shared DDPM schedule math: betas, forward q_sample, reverse steps, full sampling."""

import math

import torch
import torch.nn.functional as F


def linear_schedule(T, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, T)


def cosine_schedule(T, s=0.008):
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((steps / T + s) / (1 + s) * math.pi / 2) ** 2
    alphas_bar = f / f[0]
    betas = 1 - alphas_bar[1:] / alphas_bar[:-1]
    return betas.clamp(0, 0.999).float()


class DiffusionSchedule:
    """Caches β→α, ᾱ, posterior coeffs; q_sample and reverse steps."""

    def __init__(self, betas, device):
        self.T = len(betas)
        b = betas.to(device)
        a = 1 - b
        ab = torch.cumprod(a, dim=0)
        ab_prev = F.pad(ab[:-1], (1, 0), value=1.0)

        self.betas = b
        self.alphas = a
        self.alpha_bar = ab
        self.sqrt_ab = ab.sqrt()
        self.sqrt_1mab = (1 - ab).sqrt()

        self.post_var = b * (1 - ab_prev) / (1 - ab)
        self.post_log_var = self.post_var.clamp(min=1e-20).log()
        self.post_mean_c1 = a.sqrt() * (1 - ab_prev) / (1 - ab)
        self.post_mean_c2 = ab_prev.sqrt() * b / (1 - ab)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        s_ab = self.sqrt_ab[t][:, None, None, None]
        s_1ab = self.sqrt_1mab[t][:, None, None, None]
        return s_ab * x0 + s_1ab * noise, noise

    def reverse_step_from_eps(self, x_t, t_scalar, eps_pred):
        """DDPM reverse single step given predicted noise ε̂ (shared by cond / CFG)."""
        ab = self.alpha_bar[t_scalar]
        x0_pred = (x_t - (1 - ab).sqrt() * eps_pred) / ab.sqrt()
        x0_pred = x0_pred.clamp(-1, 1)
        c1 = self.post_mean_c1[t_scalar]
        c2 = self.post_mean_c2[t_scalar]
        mean = c1 * x_t + c2 * x0_pred
        if t_scalar == 0:
            return mean
        noise = torch.randn_like(x_t)
        log_var = self.post_log_var[t_scalar]
        return mean + (0.5 * log_var).exp() * noise

    @torch.no_grad()
    def p_sample(self, model, x_t, t_scalar):
        """One reverse step using model(x, t) → ε̂ (unconditional API)."""
        t_batch = torch.full(
            (x_t.shape[0],), t_scalar, device=x_t.device, dtype=torch.long
        )
        eps_pred = model(x_t, t_batch)
        return self.reverse_step_from_eps(x_t, t_scalar, eps_pred)

    @torch.no_grad()
    def sample(self, model, shape):
        """Sample x_0 ~ p_θ using unconditional model forward."""
        x = torch.randn(shape, device=self.betas.device)
        for t in reversed(range(self.T)):
            x = self.p_sample(model, x, t)
        return x

    @torch.no_grad()
    def sample_with_eps_fn(self, eps_fn, shape):
        """
        Sample using any ε̂(x_t, t_scalar) — e.g. classifier-free guided noise.
        eps_fn: (x_t, t_int) -> tensor same shape as x_t
        """
        x = torch.randn(shape, device=self.betas.device)
        for t in reversed(range(self.T)):
            eps_pred = eps_fn(x, t)
            x = self.reverse_step_from_eps(x, t, eps_pred)
        return x
