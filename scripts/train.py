"""Training entry point for genome diffusion model."""

import argparse
from pathlib import Path

import yaml
import torch

from genome_diffusion.data import FastaDataset
from genome_diffusion.model import GenomeDiffusionTransformer
from genome_diffusion.training import Trainer


def main():
    parser = argparse.ArgumentParser(description="Train genome diffusion model")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data", type=str, required=True, help="Path to FASTA file or directory")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Resolve device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Load data
    data_path = Path(args.data)
    if data_path.is_dir():
        fasta_files = list(data_path.glob("*.fa")) + list(data_path.glob("*.fasta")) + list(data_path.glob("*.fna"))
    else:
        fasta_files = [data_path]
    print(f"Found {len(fasta_files)} FASTA file(s)")

    data_cfg = config["data"]
    dataset = FastaDataset(
        fasta_paths=fasta_files,
        seq_len=data_cfg["seq_len"],
        stride=data_cfg["stride"],
        min_quality=data_cfg.get("min_seq_quality", 0.95),
        augment_rc=data_cfg.get("augment_rc", True),
    )
    print(f"Dataset: {len(dataset)} chunks of {data_cfg['seq_len']}bp")

    if len(dataset) == 0:
        print("ERROR: No valid sequence chunks found. Check your FASTA file(s).")
        return

    # Build model
    model_cfg = config["model"]
    model = GenomeDiffusionTransformer(
        d_model=model_cfg["d_model"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        d_ff=model_cfg["d_ff"],
        dropout=model_cfg["dropout"],
        vocab_size=model_cfg["vocab_size"],
        max_seq_len=model_cfg["max_seq_len"],
    )
    print(f"Model parameters: {model.param_count():,}")

    # Train
    trainer = Trainer(model, dataset, config, device=device)
    trainer.train(save_dir=args.save_dir)


if __name__ == "__main__":
    main()
