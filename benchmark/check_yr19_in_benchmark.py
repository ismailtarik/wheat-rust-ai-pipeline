#!/usr/bin/env python3
"""Is YellowRust19 present in the benchmark under a different file encoding?

SHA-256 matching found 0 YellowRust19 images. A re-saved / resized copy would have a different SHA-256
but (almost) the same perceptual hash. This script hashes every YellowRust19 image (pHash, 64 bit) and
counts how many benchmark images have a YellowRust19 image within --max-dist.

Usage (from benchmark/):
    python check_yr19_in_benchmark.py \
      --manifest ../data/processed/classification_v4_group/classification_manifest_group_src.csv \
      --path-col v3_destination_path \
      --yr19-dir ../data/raw/YellowRust19 --max-dist 4 \
      --out ../data/processed/classification_v4_group/yr19_phash_check.csv
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash(path):
    try:
        with Image.open(path) as im:
            g = im.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        d = dctn(np.asarray(g, dtype=np.float64), type=2)[:8, :8]
        return np.packbits((d > np.median(d)).flatten()).view(">u8")[0]
    except Exception:
        return np.uint64(0xFFFFFFFFFFFFFFFF) ^ np.uint64(0x5555555555555555)  # sentinel, never matches


def hashes(paths):
    with ThreadPoolExecutor(8) as ex:
        return np.array(list(ex.map(phash, paths)), dtype=np.uint64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--path-col", default="v3_destination_path")
    ap.add_argument("--yr19-dir", required=True)
    ap.add_argument("--max-dist", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    yr = sorted(p for p in Path(a.yr19_dir).rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    print("YellowRust19 files:", len(yr))
    HY = np.unique(hashes(yr))
    HB = hashes(df[a.path_col].tolist())
    best = np.empty(len(df), dtype=np.int16)
    for i in range(0, len(df), 256):               # chunked all-vs-all Hamming distance
        x = np.bitwise_xor(HB[i:i + 256, None], HY[None, :]).view(np.uint8).reshape(-1, len(HY), 8)
        best[i:i + 256] = POP[x].sum(-1).min(1)
    df["yr19_min_phash_dist"] = best
    df["yr19_match"] = best <= a.max_dist
    df.to_csv(a.out, index=False)

    n = int(df["yr19_match"].sum())
    print(f"\nbenchmark images with a YellowRust19 look-alike (pHash <= {a.max_dist}): {n} / {len(df)}")
    print(df.groupby("source_dataset")["yr19_match"].agg(["sum", "size"]).to_string()
          if "source_dataset" in df else "")
    print("\nby class:\n", df[df["yr19_match"]].groupby("canonical_class").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
