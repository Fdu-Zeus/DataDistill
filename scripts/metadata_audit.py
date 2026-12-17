"""Offline P0 audit of SmolDataEnvs v1.1. Outputs aggregate counts only."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import platform
import unicodedata

import pyarrow
import pyarrow.parquet as pq


REVISION = "ebb06bebbe03350a292385cf42ef4f5d47f5e074"
SPLITS = ("train", "eval_verified", "test_verified")
COLUMNS = ("task_id", "source_row_id", "kaggle_dataset", "hf_bucket",
           "bucket_prefix", "files", "difficulty_tier", "question")
KEYS = ("task_id", "source_row_id", "source", "question_hash", "file_path")


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def read_rows(data, split):
    # Project out answer, instruction, grading fields and all unused columns.
    table = pq.ParquetFile(io.BytesIO(data)).read(columns=list(COLUMNS))
    if set(table.column_names) != set(COLUMNS):
        raise ValueError(f"{split}: missing required fields")
    for r in table.to_pylist():
        if any(not isinstance(r[k], str) or not r[k].strip()
               for k in COLUMNS if k != "files"):
            raise ValueError(f"{split}: empty or invalid metadata")
        files = r["files"]
        if not isinstance(files, list) or any(not isinstance(f, str) or not f for f in files):
            raise ValueError(f"{split}: invalid file list")
        prefix = r["bucket_prefix"].strip("/")
        paths = {(r["hf_bucket"], prefix, f) for f in files}
        yield {
            "task_id": {r["task_id"]},
            "source_row_id": {r["source_row_id"]},
            "source": {normalize(r["kaggle_dataset"])},
            "question_hash": {hashlib.sha256(normalize(r["question"]).encode("utf-8")).digest()},
            "file_path": paths,
            "formats_only": bool(files) and all(
                PurePosixPath(f).suffix.lower() in {".csv", ".tsv", ".json"} for f in files
            ),
            "tier": r["difficulty_tier"],
        }


def unique(rows, key):
    return {v for r in rows for v in r[key]}


def summarize(rows):
    counts = {k: Counter(v for r in rows for v in r[k]) for k in KEYS}
    return {
        "rows": len(rows),
        "difficulty": dict(Counter(r["tier"] for r in rows)),
        "distinct": {k: len(c) for k, c in counts.items()},
        "repeated_values": {k: sum(n > 1 for n in c.values()) for k, c in counts.items()},
        "rows_in_repeated_values": {
            k: sum(any(c[v] > 1 for v in r[k]) for r in rows) for k, c in counts.items()
        },
        "empty_file_list_rows": sum(not r["file_path"] for r in rows),
        "rows_with_only_csv_tsv_json_nonempty": sum(r["formats_only"] for r in rows),
    }


def compare(left, right):
    metrics = {}
    for k in KEYS:
        overlap = unique(left, k) & unique(right, k)
        metrics[k] = {
            "shared_values": len(overlap),
            "left_rows": sum(not r[k].isdisjoint(overlap) for r in left),
            "right_rows": sum(not r[k].isdisjoint(overlap) for r in right),
        }
    return metrics


def screening(rows, held_out):
    # Count hypothetical exclusions only. No ID list or frozen data split.
    kept = rows
    removed = {}
    for key in ("source", "task_id", "source_row_id", "file_path", "question_hash"):
        forbidden = unique(held_out, key)
        remaining = [r for r in kept if r[key].isdisjoint(forbidden)]
        removed[key] = len(kept) - len(remaining)
        kept = remaining
    return {
        "incremental_exclusions": removed,
        "after_metadata_checks": summarize(kept),
        "after_metadata_and_extension_checks": summarize([r for r in kept if r["formats_only"]]),
    }


def audit(root, manifest):
    meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if meta["sha"] != REVISION:
        raise ValueError("Expected the pinned SmolDataEnvs v1.1 revision")
    inputs, rows = {}, {}
    for split in SPLITS:
        name = f"{split}-00000-of-00001.parquet"
        item, = [x for x in meta["siblings"] if x["rfilename"] == f"data/{name}"]
        data = (root / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if (len(data) != item["size"] or len(data) != item["lfs"]["size"]
                or digest != item["lfs"]["sha256"]):
            raise ValueError(f"{name}: manifest byte size or SHA-256 mismatch")
        inputs[name] = {"sha256": digest, "bytes": len(data), "manifest_verified": True}
        rows[split] = list(read_rows(data, split))
    train, dev, test = (rows[s] for s in SPLITS)
    return {
        "dataset": "FineEnvs/SmolDataEnvs",
        "revision": REVISION,
        "runtime": {"python": platform.python_version(), "pyarrow": pyarrow.__version__,
                    "unicode": unicodedata.unidata_version},
        "inputs": inputs,
        "methods": {
            "question_hash": "SHA-256 of UTF-8 after NFKC, casefold, whitespace collapse and trim",
            "source": "kaggle_dataset with NFKC, casefold, whitespace collapse and trim",
            "file_path": "exact (hf_bucket, bucket_prefix stripped of outer slashes, file)",
            "order_of_exclusions": ["source", "task_id", "source_row_id", "file_path", "question_hash"],
            "limitations": "P0 only. No raw file hash, size or executability check. No split is frozen.",
        },
        "splits": {s: summarize(rs) for s, rs in rows.items()},
        "overlap": {
            "train_vs_eval_verified": compare(train, dev),
            "train_vs_test_verified": compare(train, test),
            "eval_verified_vs_test_verified": compare(dev, test),
            "train_vs_both_verified": compare(train, dev + test),
        },
        "screening_counts_only": {
            "train_excluding_both_verified": screening(train, dev + test),
            "eval_verified_excluding_test_verified": screening(dev, test),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory containing three Parquet files")
    parser.add_argument("--manifest", type=Path, required=True, help="HF revision response with LFS metadata")
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.manifest), indent=2, sort_keys=True))
