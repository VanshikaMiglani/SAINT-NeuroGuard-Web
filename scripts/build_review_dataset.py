"""
Build a cleaner 4-class training CSV for review/demo from downloaded tabular sources.

This script avoids heavy synthetic image/text proxy conversions that were causing class collapse.
It maps the following into the fixed SAINT schema:
  - Healthy / Parkinson's: existing combined + extra Parkinson files
  - Alzheimer's: dementia tabular (OASIS-like)
  - Fatigue: human decision fatigue tabular

Outputs:
  - data/combined_all4_review_unbalanced.csv
  - data/combined_all4_review_balanced.csv
"""

from __future__ import annotations

import io
import zipfile
from datetime import datetime, UTC
from pathlib import Path

import numpy as np
import pandas as pd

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


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def nseries(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return pd.Series(np.zeros(len(df), dtype=float), index=df.index)


def minmax(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").fillna(0.0)
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-9:
        return pd.Series(np.zeros(len(s), dtype=float), index=s.index)
    return (s - lo) / (hi - lo)


def to_schema(df: pd.DataFrame) -> pd.DataFrame:
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0
    if "captured_at" not in df.columns:
        df["captured_at"] = now_iso()
    if "source" not in df.columns:
        df["source"] = "unknown"
    if "subject_id" not in df.columns:
        df["subject_id"] = [f"row_{i}" for i in range(len(df))]
    return df[FEATURE_COLUMNS + ["label", "captured_at", "source", "subject_id"]].copy()


def load_dementia_zip(dementia_zip: Path) -> pd.DataFrame:
    with zipfile.ZipFile(dementia_zip) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise FileNotFoundError("No CSV found inside dementia zip.")
        data = zf.read(csv_names[0])
    df = pd.read_csv(io.BytesIO(data))
    df.columns = [c.strip() for c in df.columns]
    return df


def build_alz_rows_from_dementia(dementia_df: pd.DataFrame) -> pd.DataFrame:
    grp = dementia_df["Group"].astype(str).str.lower()
    keep = grp.isin(["demented", "converted", "nondemented"])
    df = dementia_df.loc[keep].copy()
    label = np.where(df["Group"].astype(str).str.lower() == "nondemented", "Healthy", "Alzheimer's")

    age = nseries(df, "Age")
    mmse = nseries(df, "MMSE")
    cdr = nseries(df, "CDR")
    nwbv = nseries(df, "nWBV")

    out = pd.DataFrame(index=df.index)
    out["hold_time_ms"] = 85 + 160 * minmax(age) + 70 * minmax(1 - nwbv)
    out["flight_time_ms"] = 70 + 150 * minmax(30 - mmse) + 60 * minmax(cdr)
    out["jitter"] = 0.004 + 0.018 * minmax(cdr) + 0.01 * minmax(30 - mmse)
    out["shimmer"] = 0.008 + 0.02 * minmax(cdr) + 0.01 * minmax(1 - nwbv)

    out["mfcc_1"] = nseries(df, "MMSE")
    out["mfcc_2"] = nseries(df, "CDR")
    out["mfcc_3"] = nseries(df, "Age")
    out["mfcc_4"] = nseries(df, "EDUC")
    out["mfcc_5"] = nseries(df, "SES")
    out["mfcc_6"] = nseries(df, "eTIV")
    out["mfcc_7"] = nseries(df, "nWBV")
    out["mfcc_8"] = nseries(df, "ASF")
    out["mfcc_9"] = nseries(df, "MR Delay")
    out["mfcc_10"] = nseries(df, "Visit")
    out["mfcc_11"] = minmax(mmse)
    out["mfcc_12"] = minmax(cdr)
    out["mfcc_13"] = minmax(age)

    out["label"] = label
    out["captured_at"] = now_iso()
    out["source"] = "dementia_tabular"
    subj = dementia_df.loc[keep, "Subject ID"].astype(str).fillna("unk")
    out["subject_id"] = "dem_" + subj
    return to_schema(out)


def build_fatigue_rows(fatigue_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(fatigue_csv)
    df.columns = [c.strip() for c in df.columns]

    fatigue_level = df["Fatigue_Level"].astype(str).str.lower()
    keep = fatigue_level.isin(["low", "high"])
    df = df.loc[keep].copy()
    label = np.where(df["Fatigue_Level"].astype(str).str.lower() == "high", "Fatigue", "Healthy")

    dec_time = nseries(df, "Avg_Decision_Time_sec")
    task_switches = nseries(df, "Task_Switches")
    err = nseries(df, "Error_Rate")
    stress = nseries(df, "Stress_Level_1_10")

    out = pd.DataFrame(index=df.index)
    out["hold_time_ms"] = 90 + 220 * minmax(dec_time)
    out["flight_time_ms"] = 60 + 180 * minmax(task_switches)
    out["jitter"] = 0.004 + 0.03 * minmax(err)
    out["shimmer"] = 0.007 + 0.03 * minmax(stress)

    out["mfcc_1"] = nseries(df, "Hours_Awake")
    out["mfcc_2"] = nseries(df, "Decisions_Made")
    out["mfcc_3"] = nseries(df, "Task_Switches")
    out["mfcc_4"] = nseries(df, "Avg_Decision_Time_sec")
    out["mfcc_5"] = nseries(df, "Sleep_Hours_Last_Night")
    out["mfcc_6"] = nseries(df, "Caffeine_Intake_Cups")
    out["mfcc_7"] = nseries(df, "Stress_Level_1_10")
    out["mfcc_8"] = nseries(df, "Error_Rate")
    out["mfcc_9"] = nseries(df, "Cognitive_Load_Score")
    out["mfcc_10"] = nseries(df, "Decision_Fatigue_Score")
    out["mfcc_11"] = minmax(dec_time)
    out["mfcc_12"] = minmax(err)
    out["mfcc_13"] = minmax(stress)

    out["label"] = label
    out["captured_at"] = now_iso()
    out["source"] = "fatigue_tabular"
    out["subject_id"] = [f"fat_{i}" for i in range(len(out))]
    return to_schema(out)


def cap_per_class(df: pd.DataFrame, cap: int, seed: int = 42) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for cls, grp in df.groupby("label", sort=False):
        n = min(len(grp), cap)
        parts.append(grp.sample(n=n, random_state=seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Existing stronger Parkinson/Healthy pool.
    base = pd.read_csv(data_dir / "combined_all4_unbalanced_v2.csv")
    base["source"] = "base_v2"
    base["subject_id"] = [f"base_{i}" for i in range(len(base))]
    base = to_schema(base)

    # New dementia (tabular) and fatigue (tabular) rows.
    dementia_df = load_dementia_zip(Path("/Users/govind/Downloads/dementia.zip"))
    alz_rows = build_alz_rows_from_dementia(dementia_df)
    fatigue_rows = build_fatigue_rows(Path("/Users/govind/Downloads/human_decision_fatigue_dataset.csv"))

    merged = pd.concat([base, alz_rows, fatigue_rows], ignore_index=True)
    merged.to_csv(data_dir / "combined_all4_review_unbalanced.csv", index=False)
    print("Unbalanced counts:")
    print(merged["label"].value_counts())

    # Balanced cap for robust training.
    balanced = cap_per_class(merged, cap=2000)
    balanced.to_csv(data_dir / "combined_all4_review_balanced.csv", index=False)
    print("\nBalanced counts:")
    print(balanced["label"].value_counts())
    print(f"\nSaved: {data_dir / 'combined_all4_review_unbalanced.csv'}")
    print(f"Saved: {data_dir / 'combined_all4_review_balanced.csv'}")


if __name__ == "__main__":
    main()
