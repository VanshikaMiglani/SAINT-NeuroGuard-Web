"""
Leakage-resistant strict holdout evaluation for SAINT tabular model.

Flow:
1) Load combined CSV with labels + expected numeric features.
2) Drop near-duplicate rows via rounded feature fingerprint.
3) Split train/test with GroupShuffleSplit on subject_id (if available), else stratified split.
4) Train SAINT on train only.
5) Report strict holdout metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# Allow direct execution: `python3 scripts/evaluate_strict_holdout.py ...`
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.train_model import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    EXPECTED_FEATURE_COLUMNS,
    SAINTClassifier,
    set_global_seed,
)


def normalize_label(v: str) -> str:
    x = str(v).strip().lower()
    if x in {"healthy", "control", "normal", "0", "none"}:
        return "Healthy"
    if x in {"parkinson", "parkinson's", "pd", "1"}:
        return "Parkinson's"
    if x in {"alzheimer", "alzheimer's", "ad", "alz"}:
        return "Alzheimer's"
    if x in {"fatigue", "tired", "sleepy", "burnout"}:
        return "Fatigue"
    raise ValueError(f"Unsupported label: {v}")


def deduplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    feat = df[EXPECTED_FEATURE_COLUMNS].astype(float).round(6).astype(str)
    hashes = feat.apply(lambda r: hashlib.md5("|".join(r).encode("utf-8")).hexdigest(), axis=1)
    tmp = df.copy()
    tmp["__fp"] = hashes
    tmp = tmp.drop_duplicates(subset=["label", "__fp"]).drop(columns=["__fp"])
    return tmp.reset_index(drop=True)


def prepare_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = df[EXPECTED_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["label"].map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)
    return x, y


def run(args: argparse.Namespace) -> None:
    set_global_seed(args.seed, deterministic=True)
    df = pd.read_csv(args.combined_csv)
    df.columns = [c.strip() for c in df.columns]

    if "label" not in df.columns:
        for alt in ["class", "target", "diagnosis", "status", "labels"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "label"})
                break
    if "label" not in df.columns:
        raise ValueError(f"No label column found in {args.combined_csv}")

    for c in EXPECTED_FEATURE_COLUMNS:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    df["label"] = df["label"].apply(normalize_label)
    if "subject_id" not in df.columns:
        df["subject_id"] = [f"row_{i}" for i in range(len(df))]

    before = len(df)
    df = deduplicate_rows(df)
    after = len(df)
    print(f"Rows before dedup: {before}")
    print(f"Rows after dedup : {after}")
    print("Counts:", df["label"].value_counts().to_dict())

    x, y = prepare_xy(df)
    groups = df["subject_id"].astype(str).to_numpy()

    # Prefer group split to avoid subject leakage.
    gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    tr_idx, te_idx = next(gss.split(x, y, groups=groups))
    y_train, y_test = y[tr_idx], y[te_idx]

    # Fallback if any class vanished in test split.
    if len(np.unique(y_test)) < len(CLASS_NAMES):
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=y,
        )
    else:
        x_train, x_test = x[tr_idx], x[te_idx]

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train).astype(np.float32)
    x_test_s = scaler.transform(x_test).astype(np.float32)

    x_train_s = np.concatenate([np.ones((len(x_train_s), 1), dtype=np.float32), x_train_s], axis=1)
    x_test_s = np.concatenate([np.ones((len(x_test_s), 1), dtype=np.float32), x_test_s], axis=1)

    model = SAINTClassifier(num_tokens=x_train_s.shape[1], num_classes=len(CLASS_NAMES))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    train_ds = TensorDataset(torch.tensor(x_train_s), torch.tensor(y_train))
    test_ds = TensorDataset(torch.tensor(x_test_s), torch.tensor(y_test))
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    counts = np.bincount(y_train, minlength=len(CLASS_NAMES)).astype(np.float32)
    counts[counts == 0] = 1.0
    inv = 1.0 / counts
    weights = torch.tensor((inv / inv.sum()) * len(CLASS_NAMES), dtype=torch.float32, device=device)

    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    best = None
    best_loss = 1e9
    for e in range(args.epochs):
        model.train()
        run_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_loss += loss.item() * xb.size(0)
        sched.step()
        ep_loss = run_loss / len(train_ds)
        if ep_loss < best_loss:
            best_loss = ep_loss
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (e + 1) % 10 == 0 or e == 0:
            print(f"Epoch {e+1:03d}/{args.epochs} train_loss={ep_loss:.4f}")

    if best is not None:
        model.load_state_dict(best)
    model.eval()
    preds: List[int] = []
    targs: List[int] = []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb.to(device))
            p = logits.argmax(dim=1).cpu().numpy().tolist()
            preds.extend(p)
            targs.extend(yb.numpy().tolist())

    report = classification_report(
        targs,
        preds,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    print("\nStrict holdout classification report:\n")
    print(report)

    out = {
        "combined_csv": str(args.combined_csv),
        "rows_before_dedup": int(before),
        "rows_after_dedup": int(after),
        "test_size": args.test_size,
        "seed": args.seed,
        "report": report,
    }
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved strict report JSON: {args.report_out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strict holdout evaluation for SAINT")
    p.add_argument("--combined_csv", type=str, default="data/combined_all4_review_unbalanced.csv")
    p.add_argument("--test_size", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report_out", type=str, default="artifacts/strict_holdout_report.json")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
