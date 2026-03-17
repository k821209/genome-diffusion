"""Tests for diffusion loss function."""

import torch
from genome_diffusion.diffusion.loss import diffusion_loss, masked_accuracy
from genome_diffusion.data.tokenizer import NUM_BASES


def test_loss_positive():
    B, L = 4, 32
    logits = torch.randn(B, L, NUM_BASES)
    x_0 = torch.randint(0, NUM_BASES, (B, L))
    mask = torch.ones(B, L, dtype=torch.bool)
    loss = diffusion_loss(logits, x_0, mask)
    assert loss.item() > 0


def test_loss_zero_mask():
    """No masked positions -> zero loss."""
    B, L = 4, 32
    logits = torch.randn(B, L, NUM_BASES)
    x_0 = torch.randint(0, NUM_BASES, (B, L))
    mask = torch.zeros(B, L, dtype=torch.bool)
    loss = diffusion_loss(logits, x_0, mask)
    assert loss.item() == 0.0


def test_perfect_prediction():
    """Perfect predictions should give very low loss."""
    B, L = 4, 32
    x_0 = torch.randint(0, NUM_BASES, (B, L))
    # Create logits that strongly predict the correct class
    logits = torch.full((B, L, NUM_BASES), -10.0)
    for b in range(B):
        for l in range(L):
            logits[b, l, x_0[b, l]] = 10.0
    mask = torch.ones(B, L, dtype=torch.bool)
    loss = diffusion_loss(logits, x_0, mask)
    assert loss.item() < 0.01


def test_accuracy():
    B, L = 4, 32
    x_0 = torch.randint(0, NUM_BASES, (B, L))
    logits = torch.full((B, L, NUM_BASES), -10.0)
    for b in range(B):
        for l in range(L):
            logits[b, l, x_0[b, l]] = 10.0
    mask = torch.ones(B, L, dtype=torch.bool)
    acc = masked_accuracy(logits, x_0, mask)
    assert acc == 1.0
