"""Tests for forward diffusion process."""

import torch
from genome_diffusion.data.tokenizer import A, T, G, C, N
from genome_diffusion.diffusion.noise_schedule import NoiseSchedule
from genome_diffusion.diffusion.forward_process import ForwardProcess


def _make_clean_seq(length=100, batch_size=4):
    """Create a batch of random clean sequences."""
    return torch.randint(0, 4, (batch_size, length))


def test_no_noise_at_t0():
    """At t=0 (or very low t), almost no masking."""
    schedule = NoiseSchedule(timesteps=1000, schedule="cosine")
    fwd = ForwardProcess(schedule)
    x_0 = _make_clean_seq()
    t = torch.ones(4, dtype=torch.long)  # t=1 (minimal noise)
    x_t, mask = fwd.q_sample(x_0, t)
    # Very few positions should be masked at t=1
    mask_rate = mask.float().mean().item()
    assert mask_rate < 0.05


def test_full_noise_at_tmax():
    """At t=T, almost everything should be masked."""
    schedule = NoiseSchedule(timesteps=1000, schedule="cosine")
    fwd = ForwardProcess(schedule)
    x_0 = _make_clean_seq()
    t = torch.full((4,), 1000, dtype=torch.long)
    x_t, mask = fwd.q_sample(x_0, t)
    mask_rate = mask.float().mean().item()
    assert mask_rate > 0.95


def test_masked_positions_are_N():
    """Masked positions should have token value N."""
    schedule = NoiseSchedule(timesteps=1000, schedule="cosine")
    fwd = ForwardProcess(schedule)
    x_0 = _make_clean_seq()
    t = torch.full((4,), 500, dtype=torch.long)
    x_t, mask = fwd.q_sample(x_0, t)
    assert (x_t[mask] == N).all()


def test_unmasked_positions_preserved():
    """Unmasked positions should keep their original values."""
    schedule = NoiseSchedule(timesteps=1000, schedule="cosine")
    fwd = ForwardProcess(schedule)
    x_0 = _make_clean_seq()
    t = torch.full((4,), 500, dtype=torch.long)
    x_t, mask = fwd.q_sample(x_0, t)
    assert (x_t[~mask] == x_0[~mask]).all()


def test_monotonic_masking():
    """Higher timesteps should produce more masking on average."""
    schedule = NoiseSchedule(timesteps=1000, schedule="cosine")
    fwd = ForwardProcess(schedule)
    x_0 = _make_clean_seq(length=1000, batch_size=16)

    rates = []
    for t_val in [100, 300, 500, 700, 900]:
        t = torch.full((16,), t_val, dtype=torch.long)
        _, mask = fwd.q_sample(x_0, t)
        rates.append(mask.float().mean().item())

    # Should be monotonically increasing
    for i in range(len(rates) - 1):
        assert rates[i] < rates[i + 1]


def test_linear_schedule():
    """Linear schedule should also work."""
    schedule = NoiseSchedule(timesteps=100, schedule="linear")
    fwd = ForwardProcess(schedule)
    x_0 = _make_clean_seq()
    t = torch.full((4,), 50, dtype=torch.long)
    x_t, mask = fwd.q_sample(x_0, t)
    assert x_t.shape == x_0.shape
