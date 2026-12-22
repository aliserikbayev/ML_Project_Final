"""Replay a held-out recording into FastAPI without sending labels or future data."""
import argparse
import json
import time
import uuid
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from .data import ARTIFACTS, SENSORS, manifest, read_record
from .robustness import OUTAGE_SENSOR


def payloads(well, frame, batch_size):
    for start in range(0, len(frame), batch_size):
        chunk = frame.iloc[start:start + batch_size]
        readings = [dict(ts=int(ts), sensors={s: None if pd.isna(row.get(s)) else float(row[s])
                                              for s in SENSORS}) for ts, row in chunk.iterrows()]
        yield start, dict(well=well, readings=readings)


def send_batches(api, stream, well, frame, batch_size):
    for start, payload in payloads(well, frame, batch_size):
        body = json.dumps(payload).encode()
        req = Request(f"{api.rstrip('/')}/streams/{stream}/batches/{start}", data=body,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=120) as response:
            yield json.load(response)


def replay(args):
    options = [r for r in manifest() if r["split"] == "test"]
    split = "flow" if args.flow else "fresh" if args.fresh else "test"
    if split != "test":
        report = json.loads((ARTIFACTS / "metrics.json").read_text())
        if f"{split}_paths" not in report:
            raise SystemExit(f"The loaded experiment has no --{split} recordings.")
        allowed = set(report[f"{split}_paths"])
        rows = manifest(expanded=True, two_stage=args.flow)
        options = [r for r in rows if r["split"] == "test" and r["path"] in allowed]
    if args.list:
        for row in options:
            print(row["path"])
        return
    if args.demo:
        # Choose an illustrative replay only after selection and held-out evaluation.
        report = json.loads((ARTIFACTS / "metrics.json").read_text())
        timing = report["models"][report["selected"]][split]["event_timing"]
        examples = [r for r in timing if r["first_alert_delay_s"] is not None]
        if not examples:
            raise SystemExit("No new alert opened inside a labeled event. Use --record to inspect a miss.")
        example = max(examples, key=lambda r: (r["correctly_typed_opening"],
                                               (r["lead_to_established_s"] or 0) > 0))
        args.record = example["path"]
        print("Illustrative replay chosen after evaluation. Full metrics cover every test file.")
    if args.record:
        record = next((r for r in options if r["path"] == args.record), None)
        if not record:
            raise SystemExit("Choose a held-out path printed by --list.")
    else:
        record = next((r for r in options if r["event"] == "2"), options[0])
    frame = read_record(record)
    if args.without_ptpt:
        available = int(frame[OUTAGE_SENSOR].notna().sum())
        frame[OUTAGE_SENSOR] = float("nan")
        print(f"Simulating a {OUTAGE_SENSOR} outage. Removed {available} readings.")
    stream = args.stream or uuid.uuid4().hex
    print(f"Replaying {record['path']} as {stream}", flush=True)
    batch_size = 1 if args.pace else args.batch_size
    opened = 0
    query = urlencode({"var-stream": stream, "from": int(frame.index[0])*1000,
                       "to": int(frame.index[-1])*1000})
    print(f"Grafana: http://localhost:3000/d/well-replay/?{query}", flush=True)
    for result in send_batches(args.api, stream, record["well"], frame, batch_size):
        for alert in result["alerts"]:
            print(f"{pd.to_datetime(alert['ts'], unit='s', utc=True)} | {alert['reason']}", flush=True)
            opened += 1
        if args.pace:
            time.sleep(args.pace)
    print(f"{len(frame)} readings, {opened} alerts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--fresh", action="store_true", help="Use the event study's new test files")
    cohort.add_argument("--flow", action="store_true", help="Use the two-stage flow study test files")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--record")
    choice.add_argument("--demo", action="store_true", help="Replay a test event with a new alarm")
    parser.add_argument("--without-ptpt", action="store_true",
                        help="Replay the same recording with P-TPT removed before scoring")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--stream", help="Stable replay ID to resume or inspect")
    parser.add_argument("--batch-size", type=int, choices=range(1, 501), metavar="1..500", default=200)
    parser.add_argument("--pace", type=float, default=0, help="Seconds to wait after each reading")
    args = parser.parse_args()
    if args.pace < 0:
        parser.error("--pace must be non-negative")
    replay(args)
