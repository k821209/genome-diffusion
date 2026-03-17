"""Bidirectional Transformer backbone for genome diffusion."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.tokenizer import NUM_BASES, VOCAB_SIZE
from .embeddings import SinusoidalTimestepEmbedding, RotaryPositionEmbedding, apply_rotary_emb


class AdaLNModulation(nn.Module):
    """Adaptive Layer Norm modulation conditioned on timestep."""

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model * 6),
        )

    def forward(self, t_emb: torch.Tensor) -> tuple:
        """Produce 6 modulation parameters: gamma1, beta1, alpha1, gamma2, beta2, alpha2."""
        params = self.proj(t_emb)  # [B, 6*d_model]
        return params.chunk(6, dim=-1)


class TransformerBlock(nn.Module):
    """Transformer block with AdaLN-Zero conditioning."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        self.adaln = AdaLNModulation(d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        B, L, D = x.shape

        # AdaLN modulation parameters
        gamma1, beta1, alpha1, gamma2, beta2, alpha2 = self.adaln(t_emb)
        # Expand to [B, 1, D] for broadcasting over sequence length
        gamma1 = gamma1.unsqueeze(1)
        beta1 = beta1.unsqueeze(1)
        alpha1 = alpha1.unsqueeze(1)
        gamma2 = gamma2.unsqueeze(1)
        beta2 = beta2.unsqueeze(1)
        alpha2 = alpha2.unsqueeze(1)

        # Pre-norm + modulate
        h = self.norm1(x) * (1 + gamma1) + beta1

        # Self-attention with RoPE
        qkv = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, L, n_heads, head_dim]
        q = q.transpose(1, 2)  # [B, n_heads, L, head_dim]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Apply RoPE to q, k
        q, k = apply_rotary_emb(q, k, rope_cos, rope_sin)

        # Scaled dot-product attention
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0 if not self.training else 0.1)
        attn = attn.transpose(1, 2).reshape(B, L, D)  # [B, L, D]
        attn = self.out_proj(attn)

        # Residual with gate
        x = x + alpha1 * attn

        # FFN with AdaLN
        h = self.norm2(x) * (1 + gamma2) + beta2
        x = x + alpha2 * self.ff(h)

        return x


class GenomeDiffusionTransformer(nn.Module):
    """Bidirectional Transformer for genome sequence denoising.

    Takes a noised sequence x_t and timestep t, predicts the original
    nucleotide (A/T/G/C) at every position.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 12,
        d_ff: int = 1024,
        dropout: float = 0.1,
        vocab_size: int = VOCAB_SIZE,
        max_seq_len: int = 1024,
    ):
        super().__init__()
        self.d_model = d_model

        # Token embedding (includes N and PAD tokens)
        self.token_emb = nn.Embedding(vocab_size, d_model)

        # Timestep embedding
        self.time_emb = SinusoidalTimestepEmbedding(d_model)

        # Rotary position embedding
        self.rope = RotaryPositionEmbedding(d_model // n_heads, max_seq_len)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Final norm + output head
        self.final_norm = nn.LayerNorm(d_model)
        self.output_head = nn.Linear(d_model, NUM_BASES)  # predict A, T, G, C

        self._init_weights()

    def _init_weights(self):
        """Initialize weights following DiT conventions."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

        # Zero-init AdaLN modulation output and output head
        for block in self.blocks:
            nn.init.zeros_(block.adaln.proj[-1].weight)
            nn.init.zeros_(block.adaln.proj[-1].bias)
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x_t: Noised token IDs [B, L]
            t: Timesteps [B]

        Returns:
            logits: [B, L, 4] — predicted probability over A, T, G, C
        """
        B, L = x_t.shape

        # Embeddings
        h = self.token_emb(x_t)  # [B, L, d_model]
        t_emb = self.time_emb(t)  # [B, d_model]

        # RoPE precomputation
        rope_cos, rope_sin = self.rope(L)

        # Transformer blocks
        for block in self.blocks:
            h = block(h, t_emb, rope_cos, rope_sin)

        # Output
        h = self.final_norm(h)
        logits = self.output_head(h)  # [B, L, 4]

        return logits

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
