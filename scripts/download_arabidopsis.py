"""Download Arabidopsis thaliana reference genome (TAIR10) from Ensembl Plants."""

import urllib.request
import gzip
import shutil
from pathlib import Path


TAIR10_URL = (
    "https://ftp.ensemblgenomes.org/pub/plants/release-57/"
    "fasta/arabidopsis_thaliana/dna/"
    "Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz"
)

OUTPUT_DIR = Path("data/raw")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gz_path = OUTPUT_DIR / "Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz"
    fa_path = OUTPUT_DIR / "Arabidopsis_thaliana.TAIR10.dna.toplevel.fa"

    if fa_path.exists():
        print(f"Already exists: {fa_path}")
        return

    print(f"Downloading TAIR10 reference genome...")
    print(f"  URL: {TAIR10_URL}")
    urllib.request.urlretrieve(TAIR10_URL, gz_path)
    print(f"  Downloaded: {gz_path}")

    print("Decompressing...")
    with gzip.open(gz_path, "rb") as f_in:
        with open(fa_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)

    gz_path.unlink()
    print(f"Ready: {fa_path}")

    # Print basic stats
    n_seqs = 0
    total_len = 0
    with open(fa_path) as f:
        for line in f:
            if line.startswith(">"):
                n_seqs += 1
            else:
                total_len += len(line.strip())

    print(f"  Sequences: {n_seqs}")
    print(f"  Total length: {total_len:,} bp")


if __name__ == "__main__":
    main()
