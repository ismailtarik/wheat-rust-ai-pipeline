#!/usr/bin/env python3
"""Add a 4-valued provenance column (`source_dataset`) to the benchmark manifest (reviewer R4).

Method: SHA-256 matching. Each benchmark image keeps the SHA-256 of its original bytes, so we hash
the files of every ORIGINAL source dataset and label each benchmark image by the dataset whose
files contain that hash. No guessing from file names.

Usage (from benchmark/), one --ref NAME=DIR per original source, in PRIORITY order
(used only when the same bytes exist in two sources):

    python add_provenance.py \
      --manifest ../data/processed/classification_v4_group/classification_manifest_group.csv \
      --ref YellowRust19=../data/raw/YellowRust19 \
      --ref WheatPlantDiseases=../data/raw/data \
      --ref WheatDiseaseSmall="../data/raw/ZenodoWheatSmall" \
      --ref Mendeley="../data/raw/MendeleyWheat" \
      --out ../data/processed/classification_v4_group/classification_manifest_group_src.csv

YellowRust19 comes from Kaggle (tolgahayit/yellowrust19). If its images were copied INTO data/raw/data,
download the original again to a separate folder (kaggle datasets download -d tolgahayit/yellowrust19).
Hashes are cached in <out>.hashcache_<NAME>.csv so a re-run is instant.

Outputs: the manifest + `source_dataset` (priority winner) + `source_all` (all matching sources),
and <out>.report.json (counts per source x split, overlaps, unmatched images).
"""
import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_dir(name, root, cache):
    if cache.exists():
        s = set(pd.read_csv(cache)["sha256"])
        print(f"{name}: {len(s)} hashes (cache)")
        return s
    files = [p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
    assert files, f"{name}: no image found under {root}"
    with ThreadPoolExecutor(8) as ex:
        hs = list(ex.map(sha256_file, files))
    pd.DataFrame({"sha256": hs}).to_csv(cache, index=False)
    print(f"{name}: {len(files)} files -> {len(set(hs))} unique hashes")
    return set(hs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ref", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-col", default="new_split")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    assert "sha256" in df.columns
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    refs = []
    for r in a.ref:
        name, _, d = r.partition("=")
        assert d, f"bad --ref {r!r}"
        refs.append((name, hash_dir(name, d, Path(str(out) + f".hashcache_{name}.csv"))))

    sha = df["sha256"].astype(str)
    matches = [[n for n, s in refs if h in s] for h in sha]
    df["source_all"] = [";".join(m) if m else "UNKNOWN" for m in matches]
    df["source_dataset"] = [m[0] if m else "UNKNOWN" for m in matches]

    rep = {
        "n_images": int(len(df)),
        "per_source": df["source_dataset"].value_counts().to_dict(),
        "per_source_x_split": pd.crosstab(df["source_dataset"], df[a.split_col]).to_dict(orient="index")
        if a.split_col in df.columns else None,
        "per_source_x_class": pd.crosstab(df["source_dataset"], df["canonical_class"]).to_dict(orient="index"),
        "images_present_in_2plus_sources": int(sum(len(m) > 1 for m in matches)),
        "overlap_combinations": dict(Counter(";".join(m) for m in matches if len(m) > 1)),
        "unmatched_UNKNOWN": int((df["source_dataset"] == "UNKNOWN").sum()),
        "priority_order": [n for n, _ in refs],
    }
    df.to_csv(out, index=False)
    Path(str(out) + ".report.json").write_text(json.dumps(rep, indent=2, default=int))
    print(json.dumps({k: v for k, v in rep.items() if k != "per_source_x_class"}, indent=2, default=int))
    if rep["unmatched_UNKNOWN"]:
        print("\nWARNING: some images match no source (e.g. re-encoded when copied). "
              "Inspect rows with source_dataset == 'UNKNOWN'.")


if __name__ == "__main__":
    main()
