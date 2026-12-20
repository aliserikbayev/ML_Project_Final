"""Fetch and read the pinned public Petrobras 3W benchmark cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd

PIN = "227fce3b88b5374db806ad965d4dabb56fa97d37"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
ARTIFACTS = ROOT / "artifacts"
SENSORS = ("P-PDG", "P-TPT", "P-MON-CKP", "T-TPT", "QGL", "ABER-CKP")
EVENTS = {
    0: "Normal operation",
    1: "Abrupt increase in basic sediment and water",
    2: "Spurious closure of downhole safety valve",
    3: "Severe slugging",
    4: "Flow instability",
    5: "Rapid productivity loss",
    6: "Quick restriction in production choke",
    7: "Scaling in production choke",
    8: "Hydrate in production line",
    9: "Hydrate in service line",
}
STEP = 10
# Numeric guard for overflow-scale sensor placeholders, independent of labels or split.
MAX_MAGNITUDE = 1e15


def clean_sensors(frame):
    return frame.where(frame.abs() < MAX_MAGNITUDE)


def manifest():
    with (ROOT / "data/manifest.csv").open() as file:
        rows = list(csv.DictReader(file))
    assignments = {}
    seen = set()
    for row in rows:
        well, split = row["well"], row["split"]
        path = Path(row["path"])
        if (split not in {"train", "validation", "test"} or path in seen
                or path.parent != Path("dataset") / row["event"]
                or path.name.split("_")[0] != well or int(row["event"]) not in EVENTS):
            raise ValueError(f"Invalid manifest row: {row}")
        if assignments.setdefault(well, split) != split:
            raise ValueError(f"Well present in more than one split: {well}")
        seen.add(path)
    return rows


def git_blob(path):
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(relative, tmp):
    url = f"https://raw.githubusercontent.com/petrobras/3W/{PIN}/{relative}"
    for attempt in range(4):
        try:
            with urlopen(url, timeout=90) as reader, tmp.open("wb") as file:
                shutil.copyfileobj(reader, file)
            return
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def fetch_one(row, source):
    relative = row["path"]
    dest = RAW / relative
    if dest.exists() and git_blob(dest) == row["git_blob"]:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as output:
        tmp = Path(output.name)
    try:
        if source:
            shutil.copyfile(source / relative, tmp)
        else:
            download(relative, tmp)
        if git_blob(tmp) != row["git_blob"]:
            raise ValueError(f"Unexpected file contents: {relative}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def fetch(source=None):
    rows = manifest()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda row: fetch_one(row, source), rows))
    print(f"Verified {len(rows)} Petrobras records from {PIN[:9]}")


def read_record(row):
    data = pd.read_parquet(RAW / row["path"], columns=[*SENSORS, "class", "timestamp"])
    time = pd.to_datetime(data.pop("timestamp") if "timestamp" in data else data.index, utc=True)
    data.index = pd.DatetimeIndex(time).as_unit("s").asi8
    data = data.sort_index(kind="stable")
    # Sample the first available observation in each UTC 10-second bin.
    data = data.loc[~pd.Index(data.index // STEP).duplicated()]
    out = data.reindex(columns=[*SENSORS, "class"]).astype(float)
    out[list(SENSORS)] = clean_sensors(out[list(SENSORS)])
    return out.replace([np.inf, -np.inf], np.nan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="Local checkout of the pinned 3W release")
    fetch(parser.parse_args().source)
