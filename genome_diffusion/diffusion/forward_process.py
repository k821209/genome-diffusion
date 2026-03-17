"""Forward (noising) process for discrete absorbing-state diffusion."""

import torch

from ..data.tokenizer import N, NUM_BASES
from .noise_schedule import NoiseSchedule


class ForwardProcess:
    """Apply noise to clean sequences by masking positions with N.

    Given a clean sequence x_0, produce noised sequence x_t where each position
    is independently replaced with N with probability (1 - alpha_bar[t]).
    """

    def __init__(self, schedule: NoiseSchedule):
        self.schedule = schedule

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample x_t from q(x_t | x_0).

        Args:
            x_0: Clean token IDs [B, L], values in {0,1,2,3} (A,T,G,C)
            t: Timesteps [B], values in {1, ..., T}

        Returns:
            x_t: Noised token IDs [B, L], with some positions replaced by N
            mask: Boolean mask [B, L], True where position was masked
        """
        mask_prob = self.schedule.mask_rate(t)  # [B]
        mask_prob = mask_prob.unsqueeze(1).expand_as(x_0)  # [B, L]

        # Sample mask: each position independently masked with probability mask_prob
        uniform = torch.rand_like(mask_prob, dtype=torch.float)
        mask = uniform < mask_prob  # [B, L]

        # Apply mask: replace masked positions with N token
        x_t = x_0.clone()
        x_t[mask] = N

        return x_t, mask

    def q_sample_at_rate(self, x_0: torch.Tensor, mask_rate: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample with a specific masking rate (for evaluation)."""
        mask = torch.rand_like(x_0, dtype=torch.float) < mask_rate
        x_t = x_0.clone()
        x_t[mask] = N
        return x_t, mask
