"""
Build training-ready combined_samples.csv from downloaded public datasets.

Inputs expected (already downloaded by user):
- raw_data/tappy/Tappy Data/*.txt
- raw_data/tappy/Archived users/*.txt
- raw_data/voice/parkinsons_updrs.data

Output:
- data/combined_samples.csv

Notes:
- Produces samples in the fixed frontend/training schema.
- Labels available from these datasets are mostly Healthy/Parkinson's.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

FEATURE_COLUMNS = [
    "hold_time_ms",
    "flight_time_ms",
    "jitter",
    "shimmer",
    "mfcc_1",
    "mfcc_2",
    "mfcc_3",
    "mfcc_4",
    "mfcc_5",
    "mfcc_6",
    "mfcc_7",
    "mfcc_8",
    "mfcc_9",
    "mfcc_10",
    "mfcc_11",
    "mfcc_12",
    "mfcc_13",
]


def safe_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def zscore_proxy(vals: list[float], fallback: float = 0.0) -> float:
    if len(vals) < 2:
        return fallback
    m = mean(vals)
    s = pstdev(vals)
    if s <= 1e-9:
        return fallback
    return s / (abs(m) + 1e-9)


def parse_user_labels(user_dir: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for path in user_dir.glob("User_*.txt"):
        user_id = path.stem.replace("User_", "")
        label = "Healthy"
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.lower().startswith("parkinsons:"):
                    flag = line.split(":", 1)[1].strip().lower()
                    label = "Parkinson's" if flag == "true" else "Healthy"
                    break
        labels[user_id] = label
    return labels


def build_tappy_rows(tappy_data_dir: Path, user_labels: dict[str, str]) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []

    for fpath in tappy_data_dir.glob("*.txt"):
        # Format observed: user, date, time, key, hold, digraph, lat1, lat2
        holds: list[float] = []
        flights: list[float] = []

        with fpath.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = [p for p in line.strip().split("\t") if p != ""]
                if len(parts) < 7:
                    continue
                hold = safe_float(parts[4], default=0.0)
                flight = safe_float(parts[6], default=0.0)
                if hold > 0:
                    holds.append(hold)
                if flight > 0:
                    flights.append(flight)

        if not holds and not flights:
            continue

        hold_mean = mean(holds) if holds else 0.0
        flight_mean = mean(flights) if flights else 0.0
        jitter = zscore_proxy(holds, fallback=0.0)
        shimmer = zscore_proxy(flights, fallback=0.0)

        # MFCC proxy slots from robust moments of keystroke dynamics.
        p = lambda arr, q: sorted(arr)[min(len(arr) - 1, max(0, int((len(arr) - 1) * q)))] if arr else 0.0
        hold_p25, hold_p50, hold_p75 = p(holds, 0.25), p(holds, 0.5), p(holds, 0.75)
        flight_p25, flight_p50, flight_p75 = p(flights, 0.25), p(flights, 0.5), p(flights, 0.75)

        mfcc = [
            hold_mean,
            flight_mean,
            hold_p25,
            hold_p50,
            hold_p75,
            flight_p25,
            flight_p50,
            flight_p75,
            zscore_proxy(holds),
            zscore_proxy(flights),
            math.log1p(max(hold_mean, 0.0)),
            math.log1p(max(flight_mean, 0.0)),
            len(holds) + len(flights),
        ]

        user_id = fpath.stem.split("_")[0]
        label = user_labels.get(user_id, "Healthy")

        row: dict[str, float | str] = {
            "hold_time_ms": hold_mean,
            "flight_time_ms": flight_mean,
            "jitter": jitter,
            "shimmer": shimmer,
            **{f"mfcc_{i+1}": float(mfcc[i]) for i in range(13)},
            "label": label,
        }
        rows.append(row)

    return rows


def build_voice_rows(voice_csv: Path) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    with voice_csv.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for r in reader:
            jitter = safe_float(r.get("Jitter(%)", "0"), 0.0)
            shimmer = safe_float(r.get("Shimmer", "0"), 0.0)

            # Keep schema-compatible placeholders for typing-related fields.
            hold = 0.0
            flight = 0.0

            mfcc_like = [
                safe_float(r.get("RPDE", "0"), 0.0),
                safe_float(r.get("DFA", "0"), 0.0),
                safe_float(r.get("PPE", "0"), 0.0),
                safe_float(r.get("HNR", "0"), 0.0),
                safe_float(r.get("NHR", "0"), 0.0),
                safe_float(r.get("Jitter(Abs)", "0"), 0.0),
                safe_float(r.get("Jitter:RAP", "0"), 0.0),
                safe_float(r.get("Jitter:PPQ5", "0"), 0.0),
                safe_float(r.get("Jitter:DDP", "0"), 0.0),
                safe_float(r.get("Shimmer(dB)", "0"), 0.0),
                safe_float(r.get("Shimmer:APQ3", "0"), 0.0),
                safe_float(r.get("Shimmer:APQ5", "0"), 0.0),
                safe_float(r.get("Shimmer:APQ11", "0"), 0.0),
            ]

            row: dict[str, float | str] = {
                "hold_time_ms": hold,
                "flight_time_ms": flight,
                "jitter": jitter,
                "shimmer": shimmer,
                **{f"mfcc_{i+1}": float(mfcc_like[i]) for i in range(13)},
                # UCI telemonitoring mostly contains PD subjects.
                "label": "Parkinson's",
            }
            rows.append(row)

    return rows


def write_combined(rows: list[dict[str, float | str]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    headers = FEATURE_COLUMNS + ["label"]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, 0.0) for k in headers})


def summarize(rows: list[dict[str, float | str]]) -> None:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[str(row["label"])] += 1

    print("Built samples:", len(rows))
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build combined NeuroGuard training CSV")
    parser.add_argument("--tappy_data_dir", type=str, default="raw_data/tappy/Tappy Data")
    parser.add_argument("--tappy_users_dir", type=str, default="raw_data/tappy/Archived users")
    parser.add_argument("--voice_csv", type=str, default="raw_data/voice/parkinsons_updrs.data")
    parser.add_argument("--out_csv", type=str, default="data/combined_samples.csv")
    args = parser.parse_args()

    tappy_data_dir = Path(args.tappy_data_dir)
    tappy_users_dir = Path(args.tappy_users_dir)
    voice_csv = Path(args.voice_csv)

    if not tappy_data_dir.exists():
        raise FileNotFoundError(f"Missing tappy data dir: {tappy_data_dir}")
    if not tappy_users_dir.exists():
        raise FileNotFoundError(f"Missing tappy users dir: {tappy_users_dir}")
    if not voice_csv.exists():
        raise FileNotFoundError(f"Missing voice CSV: {voice_csv}")

    user_labels = parse_user_labels(tappy_users_dir)
    tappy_rows = build_tappy_rows(tappy_data_dir, user_labels)
    voice_rows = build_voice_rows(voice_csv)

    rows = tappy_rows + voice_rows
    write_combined(rows, Path(args.out_csv))
    summarize(rows)


if __name__ == "__main__":
    main()
