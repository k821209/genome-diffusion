# Genome Diffusion Model for Arabidopsis thaliana

## Concept

Discrete diffusion model that applies absorbing-state noise (N-masking) to DNA sequences and trains a Transformer to denoise them — analogous to image diffusion but for genome sequences.

- **Forward process**: Progressively replace nucleotides (A/T/G/C) with N at increasing rates
- **Reverse process**: Model predicts original base at each masked position
- **At t=0**: Clean sequence | **At t=T**: All Ns

## Architecture

| Component | Choice |
|-----------|--------|
| Tokenization | A=0, T=1, G=2, C=3, N=4, PAD=5 |
| Backbone | Bidirectional Transformer encoder (12 layers, d=256, 8 heads) |
| Positional encoding | RoPE (Rotary Position Embedding) |
| Timestep conditioning | AdaLN-Zero (Adaptive Layer Norm) |
| Noise schedule | Cosine (default), linear |
| Output | 4-class softmax per position (A/T/G/C) |
| Loss | Cross-entropy on masked positions only |

## Prior Work & Positioning

Existing DNA diffusion models focus on **human regulatory elements** (200-1000bp):
- **D3** (2024) — Score-entropy discrete diffusion for enhancers/promoters
- **D3LM** (2026) — Masked diffusion + Nucleotide Transformer v2
- **MDLM** (2024) — Simplified absorbing-state diffusion, tested on HG38
- **DNA-Diffusion** (2025) — Continuous diffusion, U-Net, human enhancers
- **DDSM** (2023) — Dirichlet diffusion on simplex, human promoters
- **DiscDiff** (2024) — Latent diffusion, multi-species (included Arabidopsis in benchmark)

**Our niche**: No discrete diffusion model exists specifically for **plant genomes / Arabidopsis thaliana**. Arabidopsis is ideal — small genome (~135 Mbp, 5 chromosomes), best-annotated plant genome (TAIR10), massive public data (1001 Genomes Project, 69-accession pan-genome).

## Data

- **Reference**: TAIR10 from Ensembl Plants (~135 Mbp, 5 chromosomes + organelles)
- **Population**: 1001 Genomes Project (1,135+ natural accessions)
- **Pan-genome**: 69 chromosome-level assemblies (2024)
- **Processing**: FASTA → 512bp overlapping chunks (stride 256) → tokenize → filter (≥95% valid bases)
- **Augmentation**: Reverse complement (50% probability)

## Development Phases

### Phase 1: Foundation ✅
- [x] Project scaffolding (pyproject.toml, configs, conda env)
- [x] DNA tokenizer with encode/decode/reverse complement
- [x] Noise schedules (cosine, linear) with alpha_bar computation
- [x] Forward process (absorbing-state N-masking with direct sampling)
- [x] FASTA dataset loader with chunking and quality filtering
- [x] Transformer backbone (RoPE + AdaLN-Zero, 12 layers)
- [x] Cross-entropy loss on masked positions
- [x] Training loop (AdamW, warmup + cosine LR, EMA, mixed precision)
- [x] Iterative denoising sampler (temperature, top-k, top-p)
- [x] Conditional infilling sampler
- [x] 22 tests passing
- [x] Download script for TAIR10 reference genome

### Phase 2: Training on Real Data
- [ ] Download TAIR10 reference genome
- [ ] Train on Arabidopsis chromosome sequences
- [ ] Monitor loss convergence, per-timestep accuracy
- [ ] Generate first sequences, inspect GC content and basic stats
- [ ] Tune hyperparameters (model size, T, schedule, learning rate)
- [ ] Add WandB/TensorBoard logging

### Phase 3: Evaluation & Quality
- [ ] k-mer distribution analysis (JS divergence vs real)
- [ ] GC content distribution of generated sequences
- [ ] Motif analysis (known Arabidopsis regulatory motifs)
- [ ] Biological validity checks (ORF detection, codon usage)
- [ ] Sequence diversity metrics
- [ ] Recovery accuracy at various masking rates (15%, 50%, 85%)
- [ ] Comparison with baseline (single-pass BERT-style MLM)

### Phase 4: Conditional Generation & Applications
- [ ] Sequence inpainting (fill gaps given flanking regions)
- [ ] Promoter-specific generation (conditional on genomic context)
- [ ] Long-sequence handling (sliding window / chunked attention)
- [ ] 1001 Genomes training (population-level variation)
- [ ] Variant effect prediction mode
- [ ] VLB loss integration
- [ ] DDIM-like accelerated sampling for discrete diffusion

## How to Run

```bash
# Setup
conda env create -f environment.yaml
conda activate genome-diffusion

# Download data
python scripts/download_arabidopsis.py

# Train
python scripts/train.py --data data/raw/ --config configs/default.yaml

# Generate
python scripts/sample.py --checkpoint checkpoints/checkpoint_100000.pt --num-sequences 10

# Test
pytest tests/ -v
```

## Key Equations

**Forward process** (absorbing state):
```
q(x_t | x_0) = ᾱ_t · δ(x_t, x_0) + (1 - ᾱ_t) · δ(x_t, N)
```

**Cosine schedule**:
```
ᾱ_t = cos²((t/T + s) / (1 + s) · π/2) / cos²(s / (1 + s) · π/2)
```

**Loss** (cross-entropy on masked positions):
```
L = -E_{t, x_0, x_t} [ Σ_{i: x_t[i]=N} log p_θ(x_0[i] | x_t, t) ]
```

**Reverse sampling**: Start from all-N → iteratively unmask positions from t=T to t=0, sampling from p_θ(x_0 | x_t, t) at each step.
