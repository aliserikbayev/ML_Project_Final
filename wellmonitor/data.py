"""Fetch and read the pinned public Petrobras 3W baseline cohort."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd

PIN = "227fce3b88b5374db806ad965d4dabb56fa97d37"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
ARTIFACTS = ROOT / "artifacts"
SENSORS = ("P-PDG", "P-TPT", "P-MON-CKP", "T-TPT", "QGL", "ABER-CKP")
EVENTS = {0: "Normal operation", 2: "Spurious closure of downhole safety valve",
          4: "Flow instability"}
STEP = 10


def manifest():
    with (ROOT / "data/manifest.csv").open() as file:
        return list(csv.DictReader(file))


def git_blob(path):
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(source=None):
    for row in manifest():
        relative = row["path"]
        dest = RAW / relative
        if dest.exists() and git_blob(dest) == row["git_blob"]:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as output:
            tmp = Path(output.name)
        try:
            reader = ((source / relative).open("rb") if source else
                      urlopen(f"https://raw.githubusercontent.com/petrobras/3W/{PIN}/{relative}", timeout=90))
            with reader, tmp.open("wb") as file:
                shutil.copyfileobj(reader, file)
            if git_blob(tmp) != row["git_blob"]:
                raise ValueError(f"Unexpected file contents: {relative}")
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"Verified {len(manifest())} Petrobras records from {PIN[:9]}")


def read_record(row):
    data = pd.read_parquet(RAW / row["path"])
    time = pd.to_datetime(data.pop("timestamp") if "timestamp" in data else data.index, utc=True)
    data.index = pd.DatetimeIndex(time).as_unit("s").asi8
    data = data.sort_index(kind="stable")
    # Sample the first available observation in each UTC 10-second bin.
    data = data.loc[~pd.Index(data.index // STEP).duplicated()]
    out = data.reindex(columns=[*SENSORS, "class"]).astype(float)
    return out.replace([np.inf, -np.inf], np.nan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="Local checkout of the pinned 3W release")
    fetch(parser.parse_args().source)
