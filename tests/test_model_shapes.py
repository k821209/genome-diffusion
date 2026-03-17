"""Tests for model forward pass shapes and basic functionality."""

import torch
from genome_diffusion.model import GenomeDiffusionTransformer
from genome_diffusion.data.tokenizer import N, NUM_BASES


def _small_model():
    """Create a small model for testing."""
    return GenomeDiffusionTransformer(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        dropout=0.0,
        max_seq_len=128,
    )


def test_output_shape():
    model = _small_model()
    B, L = 2, 32
    x_t = torch.randint(0, 5, (B, L))  # includes N tokens
    t = torch.randint(1, 100, (B,))
    logits = model(x_t, t)
    assert logits.shape == (B, L, NUM_BASES)


def test_output_different_seq_lengths():
    model = _small_model()
    for L in [16, 64, 128]:
        x_t = torch.randint(0, 5, (2, L))
        t = torch.randint(1, 100, (2,))
        logits = model(x_t, t)
        assert logits.shape == (2, L, NUM_BASES)


def test_gradient_flows():
    model = _small_model()
    x_t = torch.randint(0, 5, (2, 32))
    t = torch.randint(1, 100, (2,))
    logits = model(x_t, t)
    loss = logits.sum()
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"No gradient for {name}"


def test_param_count():
    model = _small_model()
    count = model.param_count()
    assert count > 0
    assert isinstance(count, int)


def test_all_n_input():
    """Model should handle all-N input (sampling start condition)."""
    model = _small_model()
    B, L = 2, 32
    x_t = torch.full((B, L), N, dtype=torch.long)
    t = torch.full((B,), 1000, dtype=torch.long)
    logits = model(x_t, t)
    assert logits.shape == (B, L, NUM_BASES)
    assert not torch.isnan(logits).any()
