"""
Train separate modality models for NeuroGuard:
- Keystroke: numeric tabular classifier
- Voice: numeric tabular classifier
- Text: TF-IDF + linear classifier

This script is designed as a pragmatic step away from mixed-modality single-table training.
Each modality model is saved independently and can be fused at inference time.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

CLASS_NAMES = ["Healthy", "Parkinson's", "Alzheimer's", "Fatigue"]


def _normalize_label(raw: str) -> str:
    x = str(raw).strip().lower()
    if x in {"healthy", "control", "normal", "none", "no impairment"}:
        return "Healthy"
    if x in {"parkinson", "parkinson's", "pd"}:
        return "Parkinson's"
    if x in {"alzheimer", "alzheimer's", "ad", "mild impairment", "very mild impairment", "moderate impairment"}:
        return "Alzheimer's"
    if x in {"fatigue", "depression", "stress", "tired"}:
        return "Fatigue"
    return raw


def _infer_label_col(df: pd.DataFrame) -> str:
    for c in ["label", "class", "target", "diagnosis"]:
        if c in df.columns:
            return c
    raise ValueError("No label column found. Expected one of: label, class, target, diagnosis")


def _prepare_numeric_xy(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(csv_path)
    label_col = _infer_label_col(df)
    y = df[label_col].map(_normalize_label)
    x = df.drop(columns=[label_col]).copy()
    for c in x.columns:
        if not pd.api.types.is_numeric_dtype(x[c]):
            x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x, y.to_numpy()


def _prepare_text_xy(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    label_col = _infer_label_col(df)
    text_col = "text" if "text" in df.columns else None
    if text_col is None:
        raise ValueError("Text dataset must contain a 'text' column.")
    x = df[text_col].fillna("").astype(str).to_numpy()
    y = df[label_col].map(_normalize_label).to_numpy()
    return x, y


def _train_numeric_model(name: str, x: pd.DataFrame, y: np.ndarray) -> tuple[Pipeline, str]:
    x_tr, x_va, y_tr, y_va = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=400,
                    class_weight="balanced",
                    multi_class="multinomial",
                    n_jobs=None,
                ),
            ),
        ]
    )
    model.fit(x_tr, y_tr)
    preds = model.predict(x_va)
    report = classification_report(y_va, preds, labels=CLASS_NAMES, zero_division=0)
    print(f"\n[{name}] validation classification report:\n{report}")
    return model, report


def _train_text_model(name: str, x: np.ndarray, y: np.ndarray) -> tuple[Pipeline, str]:
    x_tr, x_va, y_tr, y_va = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline(
        steps=[
            ("ensure_str", FunctionTransformer(lambda z: z.astype(str), validate=False)),
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=8000, min_df=2)),
            (
                "clf",
                LogisticRegression(
                    max_iter=600,
                    class_weight="balanced",
                    multi_class="multinomial",
                ),
            ),
        ]
    )
    model.fit(x_tr, y_tr)
    preds = model.predict(x_va)
    report = classification_report(y_va, preds, labels=CLASS_NAMES, zero_division=0)
    print(f"\n[{name}] validation classification report:\n{report}")
    return model, report


def _save_model(obj: Any, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(obj, f)


def run(args: argparse.Namespace) -> None:
    reports: dict[str, str] = {}
    metadata: dict[str, Any] = {"class_order": CLASS_NAMES, "models": {}}
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if args.keystroke_csv:
        xk, yk = _prepare_numeric_xy(Path(args.keystroke_csv))
        km, rep = _train_numeric_model("keystroke", xk, yk)
        out = artifacts_dir / "keystroke_model.pkl"
        _save_model(km, out)
        reports["keystroke"] = rep
        metadata["models"]["keystroke"] = {
            "path": str(out),
            "feature_columns": list(xk.columns),
            "num_samples": int(len(xk)),
        }

    if args.voice_csv:
        xv, yv = _prepare_numeric_xy(Path(args.voice_csv))
        vm, rep = _train_numeric_model("voice", xv, yv)
        out = artifacts_dir / "voice_model.pkl"
        _save_model(vm, out)
        reports["voice"] = rep
        metadata["models"]["voice"] = {
            "path": str(out),
            "feature_columns": list(xv.columns),
            "num_samples": int(len(xv)),
        }

    if args.text_csv:
        xt, yt = _prepare_text_xy(Path(args.text_csv))
        tm, rep = _train_text_model("text", xt, yt)
        out = artifacts_dir / "text_model.pkl"
        _save_model(tm, out)
        reports["text"] = rep
        metadata["models"]["text"] = {
            "path": str(out),
            "feature_type": "tfidf",
            "num_samples": int(len(xt)),
        }

    (artifacts_dir / "modality_reports.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8"
    )
    (artifacts_dir / "modality_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"\nSaved modality artifacts to: {artifacts_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train separate modality models for NeuroGuard.")
    p.add_argument("--keystroke_csv", type=str, default="", help="CSV path for keystroke modality.")
    p.add_argument("--voice_csv", type=str, default="", help="CSV path for voice modality.")
    p.add_argument("--text_csv", type=str, default="", help="CSV path for text modality.")
    p.add_argument("--artifacts_dir", type=str, default="artifacts/modality", help="Output folder.")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
