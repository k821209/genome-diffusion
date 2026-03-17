"""DNA sequence tokenizer for discrete diffusion."""

import torch
import numpy as np


# Token IDs
A = 0
T = 1
G = 2
C = 3
N = 4  # Mask / absorbing state
PAD = 5

VOCAB_SIZE = 6
NUM_BASES = 4  # A, T, G, C (prediction targets)

# Lookup tables
CHAR_TO_ID = {"A": A, "T": T, "G": G, "C": C, "N": N}
ID_TO_CHAR = {A: "A", T: "T", G: "G", C: "C", N: "N", PAD: "."}

# Complement mapping for reverse complement augmentation
COMPLEMENT = {A: T, T: A, G: C, C: G, N: N, PAD: PAD}


class DNATokenizer:
    """Tokenize DNA sequences to integer tensors and back."""

    def __init__(self):
        self.char_to_id = CHAR_TO_ID
        self.id_to_char = ID_TO_CHAR
        self.vocab_size = VOCAB_SIZE
        self.mask_id = N
        self.pad_id = PAD

    def encode(self, seq: str) -> torch.Tensor:
        """Encode a DNA string to a tensor of token IDs.

        Unknown characters (not ATGCN) are mapped to N.
        """
        ids = [self.char_to_id.get(c.upper(), N) for c in seq]
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, ids: torch.Tensor) -> str:
        """Decode a tensor of token IDs back to a DNA string."""
        return "".join(self.id_to_char.get(i.item(), "?") for i in ids)

    def encode_batch(self, seqs: list[str], max_len: int | None = None) -> torch.Tensor:
        """Encode a batch of sequences, padding to max_len if given."""
        encoded = [self.encode(s) for s in seqs]
        if max_len is None:
            max_len = max(len(e) for e in encoded)
        batch = torch.full((len(encoded), max_len), PAD, dtype=torch.long)
        for i, e in enumerate(encoded):
            length = min(len(e), max_len)
            batch[i, :length] = e[:length]
        return batch

    def decode_batch(self, ids: torch.Tensor) -> list[str]:
        """Decode a batch of token ID tensors."""
        return [self.decode(row) for row in ids]

    @staticmethod
    def reverse_complement(ids: torch.Tensor) -> torch.Tensor:
        """Return the reverse complement of a tokenized sequence."""
        rc = torch.tensor([COMPLEMENT[i.item()] for i in ids], dtype=torch.long)
        return rc.flip(0)

    @staticmethod
    def sequence_quality(ids: torch.Tensor) -> float:
        """Fraction of positions that are valid bases (A/T/G/C)."""
        valid = (ids >= A) & (ids <= C)
        return valid.float().mean().item()
