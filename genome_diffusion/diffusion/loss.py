"""Loss functions for genome diffusion training."""

import torch
import torch.nn.functional as F

from ..data.tokenizer import NUM_BASES


def diffusion_loss(
    logits: torch.Tensor,
    x_0: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy loss on masked positions only.

    Args:
        logits: Model predictions [B, L, NUM_BASES] (over A, T, G, C)
        x_0: Clean target sequence [B, L]
        mask: Boolean mask [B, L], True at positions that were masked with N

    Returns:
        Scalar loss averaged over all masked positions.
    """
    # Select only masked positions
    logits_masked = logits[mask]  # [num_masked, NUM_BASES]
    targets_masked = x_0[mask]  # [num_masked]

    if logits_masked.numel() == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    loss = F.cross_entropy(logits_masked, targets_masked)
    return loss


def masked_accuracy(
    logits: torch.Tensor,
    x_0: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    """Accuracy of predictions at masked positions."""
    preds = logits[mask].argmax(dim=-1)
    targets = x_0[mask]
    if targets.numel() == 0:
        return 0.0
    return (preds == targets).float().mean().item()
