"""Fetch one small, pinned train-only CSV for the P0 sandbox smoke check."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

import requests

from metadata_audit import KEYS, REVISION, SPLITS, read_rows, unique


TASK = "0001_170_1170198_qa_3"
SOURCE = "zhangjuefei/birds-bones-and-living-habits"
BUCKET = "AdithyaSK/jupyter-agent-kaggle-all"
PREFIX = "zhangjuefei__birds-bones-and-living-habits"
FILE = "bird.csv"
SHA256 = "9d029ba23d2eb3e278d6ae823cbc9f3bdaa1b3c45fe0ec9bb93562d44a5ec0b6"
URL = f"https://huggingface.co/buckets/{BUCKET}/resolve/{quote(PREFIX)}/{quote(FILE)}"
CAP = 1 << 20


def check_split(root, manifest):
    meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if meta["sha"] != REVISION:
        raise ValueError("Wrong dataset revision")
    rows = {}
    for split in SPLITS:
        name = f"{split}-00000-of-00001.parquet"
        data = (root / name).read_bytes()
        item, = [r for r in meta["siblings"] if r["rfilename"] == "data/" + name]
        if hashlib.sha256(data).hexdigest() != item["lfs"]["sha256"]:
            raise ValueError("Input Parquet SHA-256 mismatch")
        rows[split] = list(read_rows(data, split))
    match, = [r for r in rows["train"] if r["task_id"] == {TASK}]
    if match["source"] != {SOURCE} or match["file_path"] != {(BUCKET, PREFIX, FILE)}:
        raise ValueError("Unexpected train fixture metadata")
    held = rows["eval_verified"] + rows["test_verified"]
    if any(not match[k].isdisjoint(unique(held, k)) for k in KEYS):
        raise ValueError("Fixture overlaps held-out metadata")
    if any(f.casefold() == FILE.casefold() for _, _, f in unique(held, "file_path")):
        raise ValueError("Fixture filename reused in a held-out split")


def fetch():
    with requests.Session() as session:
        session.trust_env = False  # do not send .netrc, bearer tokens or proxy credentials
        proxy = requests.utils.get_environ_proxies(URL).get("https")
        if proxy and not urlsplit(proxy).username and not urlsplit(proxy).password:
            session.proxies["https"] = proxy
        url = URL
        for _ in range(6):
            parsed = urlsplit(url)
            host = parsed.hostname or ""
            if (parsed.scheme != "https" or parsed.username or parsed.password
                    or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))):
                raise ValueError("Unexpected download host")
            session.cookies.clear()
            with session.get(url, stream=True, allow_redirects=False, timeout=(10, 20)) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["Location"])
                    continue
                if response.status_code != 200:
                    raise RuntimeError(f"Public bucket returned HTTP {response.status_code}")
                if int(response.headers.get("Content-Length", "0")) >= CAP:
                    raise ValueError("Fixture too large")
                data = response.raw.read(CAP, decode_content=True)
                if not data or len(data) >= CAP:
                    raise ValueError("Fixture must have between 1 and 1048575 bytes")
                return data
    raise RuntimeError("Too many redirects")


def main(root, manifest, dest):
    check_split(root, manifest)
    data = fetch()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Public bucket contents have changed since P0")
    csv_rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    header = next(csv_rows)
    if len(header) < 2 or len(header) > 256:
        raise ValueError("Invalid CSV header")
    count = 0
    for row in csv_rows:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError("Ragged CSV")
        count += 1
    if not count:
        raise ValueError("No CSV records")
    report = {
        "dataset": "FineEnvs/SmolDataEnvs", "revision": REVISION, "split": "train",
        "task_id": TASK, "kaggle_dataset": SOURCE, "hf_bucket": BUCKET,
        "bucket_prefix": PREFIX, "files": [FILE], "path": FILE, "source_url": URL,
        "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
        "data_rows": count, "columns": len(header),
        "excluded_overlap_against": ["eval_verified", "test_verified"],
        "checked_keys": [*KEYS, "filename_casefold"],
        "scope": "P0 input only. Other raw file contents have not been compared.",
    }
    dest.mkdir(exist_ok=True)
    for name, payload in ((FILE, data), ("metadata.json", (json.dumps(report, indent=2) + "\n").encode())):
        path = dest / name
        if path.is_file() and path.read_bytes() == payload:
            continue
        with path.open("xb") as out:
            out.write(payload)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=Path("data.json"))
    parser.add_argument("--dest", type=Path, default=Path("p0_fixture"))
    args = parser.parse_args()
    try:
        main(args.root, args.manifest, args.dest)
    except requests.RequestException as e:
        raise SystemExit(f"Public bucket request failed: {type(e).__name__}") from None
