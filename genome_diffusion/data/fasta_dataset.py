"""FASTA dataset for loading and chunking genome sequences."""

import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .tokenizer import DNATokenizer, N, PAD


class FastaDataset(Dataset):
    """Dataset that loads FASTA files and yields fixed-length sequence chunks.

    Sequences are parsed, filtered by quality, chunked into overlapping windows,
    and tokenized. Supports reverse complement augmentation.
    """

    def __init__(
        self,
        fasta_paths: list[str | Path],
        seq_len: int = 512,
        stride: int = 256,
        min_quality: float = 0.95,
        augment_rc: bool = True,
    ):
        self.seq_len = seq_len
        self.stride = stride
        self.min_quality = min_quality
        self.augment_rc = augment_rc
        self.tokenizer = DNATokenizer()
        self.chunks: list[torch.Tensor] = []

        for path in fasta_paths:
            self._load_fasta(Path(path))

    def _load_fasta(self, path: Path):
        """Parse a FASTA file and extract sequence chunks."""
        try:
            from Bio import SeqIO

            for record in SeqIO.parse(str(path), "fasta"):
                self._process_sequence(str(record.seq))
        except ImportError:
            self._parse_fasta_simple(path)

    def _parse_fasta_simple(self, path: Path):
        """Simple FASTA parser without BioPython dependency."""
        current_seq = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if current_seq:
                        self._process_sequence("".join(current_seq))
                        current_seq = []
                elif line:
                    current_seq.append(line)
            if current_seq:
                self._process_sequence("".join(current_seq))

    def _process_sequence(self, seq: str):
        """Chunk a sequence into overlapping windows and filter by quality."""
        if len(seq) < self.seq_len:
            return

        for start in range(0, len(seq) - self.seq_len + 1, self.stride):
            chunk = seq[start : start + self.seq_len]
            ids = self.tokenizer.encode(chunk)

            if self.tokenizer.sequence_quality(ids) >= self.min_quality:
                self.chunks.append(ids)

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> torch.Tensor:
        ids = self.chunks[idx]

        if self.augment_rc and random.random() < 0.5:
            ids = self.tokenizer.reverse_complement(ids)

        return ids
