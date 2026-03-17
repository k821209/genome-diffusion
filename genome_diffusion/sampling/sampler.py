"""Iterative denoising sampler for genome sequence generation."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.tokenizer import N, NUM_BASES
from ..diffusion.noise_schedule import NoiseSchedule


class DiffusionSampler:
    """Generate genome sequences by iterative denoising.

    Starts from a fully masked sequence (all N) and progressively unmasks
    positions from t=T down to t=0.
    """

    def __init__(
        self,
        model: nn.Module,
        schedule: NoiseSchedule,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 0.0,
    ):
        self.model = model
        self.schedule = schedule
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        verbose: bool = False,
    ) -> torch.Tensor:
        """Generate sequences from scratch.

        Args:
            batch_size: Number of sequences to generate
            seq_len: Length of each sequence
            device: Device to run on
            verbose: Print progress

        Returns:
            Generated token IDs [B, L]
        """
        self.model.eval()
        T = self.schedule.timesteps

        # Start from fully masked sequence
        x_t = torch.full((batch_size, seq_len), N, dtype=torch.long, device=device)

        for t in range(T, 0, -1):
            t_tensor = torch.full((batch_size,), t, dtype=torch.long, device=device)

            # Model predicts p(x_0 | x_t, t)
            logits = self.model(x_t, t_tensor)  # [B, L, 4]

            # Apply temperature and sampling strategy
            probs = self._sample_probs(logits)  # [B, L, 4]

            # Determine which positions to unmask at this step
            # Expected number of masked positions at t-1 vs t
            mask_rate_t = self.schedule.mask_rate(t_tensor[0:1]).item()
            mask_rate_prev = self.schedule.mask_rate(
                torch.tensor([t - 1], device=device)
            ).item()

            # Positions currently masked
            is_masked = (x_t == N)

            if t == 1:
                # Last step: unmask everything
                sampled = torch.multinomial(
                    probs.view(-1, NUM_BASES), 1
                ).view(batch_size, seq_len)
                x_t = torch.where(is_masked, sampled, x_t)
            else:
                # Unmask a fraction of positions
                # Probability of unmasking each currently-masked position
                if mask_rate_t > 0:
                    unmask_prob = (mask_rate_t - mask_rate_prev) / mask_rate_t
                else:
                    unmask_prob = 1.0

                unmask_draw = torch.rand_like(x_t, dtype=torch.float)
                should_unmask = is_masked & (unmask_draw < unmask_prob)

                sampled = torch.multinomial(
                    probs.view(-1, NUM_BASES), 1
                ).view(batch_size, seq_len)
                x_t = torch.where(should_unmask, sampled, x_t)

            if verbose and t % 100 == 0:
                n_masked = (x_t == N).sum().item()
                total = batch_size * seq_len
                print(f"  t={t:4d} | masked: {n_masked}/{total} ({100*n_masked/total:.1f}%)")

        return x_t

    @torch.no_grad()
    def infill(
        self,
        x_0: torch.Tensor,
        mask: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Conditional generation: fill in masked positions given context.

        Args:
            x_0: Partially known sequence [B, L] (masked positions should be N)
            mask: Boolean mask [B, L], True at positions to generate
            device: Device

        Returns:
            Completed sequence [B, L]
        """
        self.model.eval()
        T = self.schedule.timesteps
        B, L = x_0.shape

        x_t = x_0.clone().to(device)
        mask = mask.to(device)

        for t in range(T, 0, -1):
            t_tensor = torch.full((B,), t, dtype=torch.long, device=device)
            logits = self.model(x_t, t_tensor)
            probs = self._sample_probs(logits)

            is_masked = (x_t == N) & mask  # Only touch positions we need to generate

            if t == 1:
                sampled = torch.multinomial(probs.view(-1, NUM_BASES), 1).view(B, L)
                x_t = torch.where(is_masked, sampled, x_t)
            else:
                mask_rate_t = self.schedule.mask_rate(t_tensor[0:1]).item()
                mask_rate_prev = self.schedule.mask_rate(torch.tensor([t - 1], device=device)).item()
                unmask_prob = (mask_rate_t - mask_rate_prev) / mask_rate_t if mask_rate_t > 0 else 1.0

                unmask_draw = torch.rand_like(x_t, dtype=torch.float)
                should_unmask = is_masked & (unmask_draw < unmask_prob)
                sampled = torch.multinomial(probs.view(-1, NUM_BASES), 1).view(B, L)
                x_t = torch.where(should_unmask, sampled, x_t)

        return x_t

    def _sample_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply temperature and top-k/top-p filtering."""
        logits = logits / max(self.temperature, 1e-8)

        if self.top_k > 0:
            topk_vals, _ = logits.topk(self.top_k, dim=-1)
            threshold = topk_vals[..., -1:]
            logits = logits.masked_fill(logits < threshold, float("-inf"))

        if self.top_p > 0:
            sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
            cumprobs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
            mask = cumprobs - sorted_logits.softmax(dim=-1) > self.top_p
            sorted_logits[mask] = float("-inf")
            logits = sorted_logits.scatter(-1, sorted_idx, sorted_logits)

        return F.softmax(logits, dim=-1)
