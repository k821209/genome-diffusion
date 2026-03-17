"""Noise schedules for discrete absorbing-state diffusion."""

import math

import torch


class NoiseSchedule:
    """Manages the masking probability schedule for discrete diffusion.

    In absorbing-state diffusion, alpha_bar[t] is the probability that a position
    remains unmasked at timestep t. At t=0, alpha_bar=1 (clean). At t=T, alpha_bar~0 (all masked).
    """

    def __init__(self, timesteps: int = 1000, schedule: str = "cosine", s: float = 0.008):
        self.timesteps = timesteps
        self.schedule = schedule

        if schedule == "cosine":
            alpha_bar = self._cosine_schedule(timesteps, s)
        elif schedule == "linear":
            alpha_bar = self._linear_schedule(timesteps)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        self.alpha_bar = alpha_bar  # [T+1], alpha_bar[0]=1.0
        # beta[t] = 1 - alpha_bar[t] / alpha_bar[t-1]
        self.beta = 1.0 - self.alpha_bar[1:] / self.alpha_bar[:-1]
        self.beta = self.beta.clamp(max=0.999)

    def _cosine_schedule(self, T: int, s: float) -> torch.Tensor:
        """Cosine schedule following Nichol & Dhariwal (2021)."""
        steps = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = f / f[0]
        return alpha_bar.float()

    def _linear_schedule(self, T: int, beta_min: float = 1e-4, beta_max: float = 0.02) -> torch.Tensor:
        """Linear beta schedule."""
        betas = torch.linspace(beta_min, beta_max, T, dtype=torch.float64)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        # Prepend 1.0 for t=0
        alpha_bar = torch.cat([torch.tensor([1.0], dtype=torch.float64), alpha_bar])
        return alpha_bar.float()

    def mask_rate(self, t: torch.Tensor) -> torch.Tensor:
        """Get the masking probability (1 - alpha_bar) for given timesteps."""
        return 1.0 - self.alpha_bar[t]

    def to(self, device: torch.device) -> "NoiseSchedule":
        """Move schedule tensors to device."""
        self.alpha_bar = self.alpha_bar.to(device)
        self.beta = self.beta.to(device)
        return self
