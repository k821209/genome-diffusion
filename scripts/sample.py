"""Generate genome sequences using a trained diffusion model."""

import argparse
from pathlib import Path

import yaml
import torch

from genome_diffusion.data.tokenizer import DNATokenizer
from genome_diffusion.model import GenomeDiffusionTransformer
from genome_diffusion.diffusion.noise_schedule import NoiseSchedule
from genome_diffusion.sampling import DiffusionSampler


def main():
    parser = argparse.ArgumentParser(description="Generate genome sequences")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num-sequences", type=int, default=10)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--output", type=str, default="data/generated/samples.fa")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ckpt["config"]

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Build model and load weights
    model_cfg = config["model"]
    model = GenomeDiffusionTransformer(
        d_model=model_cfg["d_model"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        d_ff=model_cfg["d_ff"],
        dropout=0.0,  # No dropout during sampling
        vocab_size=model_cfg["vocab_size"],
        max_seq_len=model_cfg["max_seq_len"],
    ).to(device)

    # Use EMA weights if available
    if "ema" in ckpt:
        model.load_state_dict(ckpt["ema"])
    else:
        model.load_state_dict(ckpt["model"])

    # Build sampler
    diff_cfg = config["diffusion"]
    schedule = NoiseSchedule(
        timesteps=diff_cfg["timesteps"],
        schedule=diff_cfg["schedule"],
    ).to(device)

    sampler = DiffusionSampler(
        model=model,
        schedule=schedule,
        temperature=args.temperature,
    )

    # Generate
    print(f"Generating {args.num_sequences} sequences of length {args.seq_len}...")
    sequences = sampler.sample(
        batch_size=args.num_sequences,
        seq_len=args.seq_len,
        device=device,
        verbose=True,
    )

    # Decode and save as FASTA
    tokenizer = DNATokenizer()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        for i, seq_ids in enumerate(sequences):
            seq_str = tokenizer.decode(seq_ids)
            f.write(f">generated_{i:04d} len={args.seq_len}\n")
            # Write in 80-char lines
            for j in range(0, len(seq_str), 80):
                f.write(seq_str[j : j + 80] + "\n")

    print(f"Saved {args.num_sequences} sequences to {output_path}")

    # Quick stats
    for i in range(min(3, args.num_sequences)):
        seq = tokenizer.decode(sequences[i])
        gc = (seq.count("G") + seq.count("C")) / len(seq)
        n_count = seq.count("N")
        print(f"  seq {i}: GC={gc:.3f}, remaining_N={n_count}")


if __name__ == "__main__":
    main()
