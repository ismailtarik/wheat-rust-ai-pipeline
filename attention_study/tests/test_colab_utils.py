import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from attention_study.colab_utils import prepare_manifest, detect_prefix


def _mk(tmp_path, groups_ok=True):
    root = tmp_path / "data"
    rows = []
    for i in range(6):
        f = root / "cls" / f"{i}.jpg"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
        split = ["train", "train", "val", "val", "test", "test"][i]
        g = i // 2 if groups_ok else i % 2          # i%2 : un groupe sur plusieurs partitions
        rows.append(dict(v3_destination_path=f"/old/drive/v3/cls/{i}.jpg", new_split=split,
                         canonical_class="c", group_id=g))
    m = tmp_path / "m.csv"
    pd.DataFrame(rows).to_csv(m, index=False)
    return m, root


def test_detect_prefix():
    assert detect_prefix(["/a/b/c/1.jpg", "/a/b/d/2.jpg"]) == "/a/b"


def test_missing_files_detected(tmp_path):
    m, root = _mk(tmp_path)
    with pytest.raises(FileNotFoundError):
        prepare_manifest(m, tmp_path / "out.csv", tmp_path / "vide", old_prefix="/old/drive/v3")


def test_valid_group_split_passes_and_rewrites_paths(tmp_path):
    m, root = _mk(tmp_path)
    df, rep = prepare_manifest(m, tmp_path / "out.csv", root, old_prefix="/old/drive/v3")
    assert rep["groups_spanning_several_splits"] == 0 and rep["n_missing_files"] == 0
    assert df["v3_destination_path"].iloc[0] == str(root / "cls" / "0.jpg")


def test_group_leak_across_splits_is_rejected(tmp_path):
    m, root = _mk(tmp_path, groups_ok=False)
    with pytest.raises(ValueError):
        prepare_manifest(m, tmp_path / "out.csv", root, old_prefix="/old/drive/v3")
