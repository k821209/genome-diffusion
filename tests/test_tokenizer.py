"""Tests for DNA tokenizer."""

import torch
from genome_diffusion.data.tokenizer import DNATokenizer, A, T, G, C, N, PAD


def test_encode_decode_roundtrip():
    tok = DNATokenizer()
    seq = "ATGCATGC"
    ids = tok.encode(seq)
    assert tok.decode(ids) == seq


def test_encode_unknown_chars():
    tok = DNATokenizer()
    ids = tok.encode("ATXYZ")
    assert ids[0] == A
    assert ids[1] == T
    assert ids[2] == N  # X -> N
    assert ids[3] == N  # Y -> N
    assert ids[4] == N  # Z -> N


def test_encode_lowercase():
    tok = DNATokenizer()
    ids = tok.encode("atgc")
    expected = torch.tensor([A, T, G, C])
    assert torch.equal(ids, expected)


def test_reverse_complement():
    tok = DNATokenizer()
    ids = tok.encode("ATGC")
    rc = tok.reverse_complement(ids)
    assert tok.decode(rc) == "GCAT"


def test_reverse_complement_palindrome():
    tok = DNATokenizer()
    ids = tok.encode("ATAT")
    rc = tok.reverse_complement(ids)
    assert tok.decode(rc) == "ATAT"


def test_batch_encode():
    tok = DNATokenizer()
    batch = tok.encode_batch(["ATG", "ATGCATGC"], max_len=8)
    assert batch.shape == (2, 8)
    assert batch[0, 3] == PAD
    assert batch[1, 7] == C


def test_sequence_quality():
    tok = DNATokenizer()
    # All valid
    ids = tok.encode("ATGC")
    assert tok.sequence_quality(ids) == 1.0
    # Half valid
    ids = tok.encode("ATNN")
    assert abs(tok.sequence_quality(ids) - 0.5) < 1e-6
