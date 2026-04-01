"""
SAINT-based multimodal tabular training pipeline for Neuro-Native.

This script trains a multi-class classifier on:
1) Tappy Keystroke dataset (CSV)
2) UCI Parkinson's Voice dataset (CSV)

Core features:
- Robust CSV loading with label inference utilities
- Z-transform normalization for all numeric features
- SAINT architecture (self-attention + intersample attention)
- [CLS] token inserted as the first transformer token
- ONNX export utility for browser inference (onnxruntime-web)

Usage example:
    python scripts/train_model.py \
      --tappy_csv data/tappy.csv \
      --voice_csv data/voice.csv \
      --epochs 50 \
      --batch_size 128 \
      --onnx_out model.onnx
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

# Fixed class order required by the product contract.
CLASS_NAMES = ["Healthy", "Parkinson's", "Alzheimer's", "Fatigue"]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
EXPECTED_FEATURE_COLUMNS = [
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


@dataclass
class TrainArtifacts:
    model: nn.Module
    scaler: StandardScaler
    feature_columns: List[str]
    metrics_report: str


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Seed python/numpy/torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            # Some ops/backends may not support full determinism; continue with best effort.
            pass


class TabularDataset(Dataset):
    """Small torch dataset wrapper for tabular tensors."""

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


class SAINTBlock(nn.Module):
    """
    Single SAINT block:
    - Feature-wise self-attention (within each sample)
    - Intersample attention (across samples at each token position)
    - MLP with residual connections
    """

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.self_attn_norm = nn.LayerNorm(dim)

        # This attention runs on [tokens, batch, dim], so batch_first must be False.
        self.intersample_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=False)
        self.intersample_norm = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, num_tokens, dim]
        self_out, _ = self.self_attn(x, x, x, need_weights=False)
        x = self.self_attn_norm(x + self_out)

        # Intersample attention is applied token-wise by transposing:
        # [batch, tokens, dim] -> [tokens, batch, dim], then attention across batch.
        x_t = x.transpose(0, 1)
        inter_out, _ = self.intersample_attn(x_t, x_t, x_t, need_weights=False)
        x = self.intersample_norm(x + inter_out.transpose(0, 1))

        return x + self.ffn(x)


class SAINTClassifier(nn.Module):
    """
    SAINT classifier for continuous tabular inputs.

    Input shape: [batch, num_features_plus_cls]
    - The first column is expected to be the explicit [CLS] token value.
    """

    def __init__(
        self,
        num_tokens: int,
        dim: int = 128,
        depth: int = 4,
        heads: int = 8,
        dropout: float = 0.1,
        num_classes: int = 4,
    ):
        super().__init__()
        self.num_tokens = num_tokens

        # Separate per-token scalar embedding: each scalar feature becomes a dense token vector.
        self.token_embed = nn.Linear(1, dim)

        self.blocks = nn.ModuleList([SAINTBlock(dim=dim, heads=heads, dropout=dropout) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, tokens] -> [batch, tokens, 1]
        x = x.unsqueeze(-1)
        x = self.token_embed(x)

        for block in self.blocks:
            x = block(x)

        # Classification token is always index 0 by construction.
        cls_repr = self.final_norm(x[:, 0, :])
        return self.head(cls_repr)


def _normalize_label(raw_label: str) -> str:
    """Map raw dataset labels into project classes."""
    label = str(raw_label).strip().lower()

    if label in {"healthy", "control", "normal", "0", "none"}:
        return "Healthy"
    if label in {"parkinson", "parkinson's", "pd", "1"}:
        return "Parkinson's"
    if label in {"alzheimer", "alzheimer's", "ad", "alz"}:
        return "Alzheimer's"
    if label in {"fatigue", "tired", "sleepy", "burnout"}:
        return "Fatigue"

    raise ValueError(f"Unsupported label value: {raw_label}")


def _infer_label_column(df: pd.DataFrame) -> str:
    for candidate in ["label", "class", "target", "status", "diagnosis"]:
        if candidate in df.columns:
            return candidate
    raise ValueError(
        "Could not infer label column. Expected one of: label, class, target, status, diagnosis"
    )


def _load_and_prepare_single_csv(csv_path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(csv_path)
    label_col = _infer_label_column(df)

    labels = df[label_col].apply(_normalize_label)
    features = df.drop(columns=[label_col]).copy()

    # Keep numeric data only; if IDs are present they should be dropped by this conversion.
    for col in list(features.columns):
        if not pd.api.types.is_numeric_dtype(features[col]):
            features[col] = pd.to_numeric(features[col], errors="coerce")

    features = features.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median(numeric_only=True)).fillna(0.0)

    return features, labels


def _align_to_expected_schema(features: pd.DataFrame) -> pd.DataFrame:
    """
    Align features to the browser/live inference schema.
    Missing columns are filled with 0.0 and extra columns are dropped.
    """
    present = set(features.columns)
    for col in EXPECTED_FEATURE_COLUMNS:
        if col not in present:
            features[col] = 0.0
    return features.reindex(columns=EXPECTED_FEATURE_COLUMNS, fill_value=0.0)


def load_multimodal_data(
    tappy_csv: Path,
    voice_csv: Path,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Load both modality datasets and align feature spaces by union of columns.

    Missing modality-specific columns are filled with 0.0 after alignment.
    """
    tappy_x, tappy_y = _load_and_prepare_single_csv(tappy_csv)
    voice_x, voice_y = _load_and_prepare_single_csv(voice_csv)

    all_columns = sorted(set(tappy_x.columns).union(set(voice_x.columns)))
    tappy_x = tappy_x.reindex(columns=all_columns, fill_value=0.0)
    voice_x = voice_x.reindex(columns=all_columns, fill_value=0.0)

    features = pd.concat([tappy_x, voice_x], axis=0, ignore_index=True)
    labels_str = pd.concat([tappy_y, voice_y], axis=0, ignore_index=True)

    labels = labels_str.map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)
    return features, labels


def load_combined_data(combined_csv: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Load a pre-combined training CSV (e.g., collected from frontend/backend).
    Requires a label-like column and numeric feature columns.
    """
    features, labels = _load_and_prepare_single_csv(combined_csv)
    features = _align_to_expected_schema(features)
    y = labels.map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)
    return features, y


def preprocess_features(features_df: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler, List[str]]:
    """
    Apply z-transform scaling and prepend explicit [CLS] token column.

    Returns:
      X_with_cls: np.ndarray [n_samples, 1 + n_features]
      scaler: fitted StandardScaler
      feature_columns: ordered original feature names
    """
    feature_columns = list(features_df.columns)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features_df.to_numpy(dtype=np.float32))

    # Insert [CLS] as first scalar token with constant value 1.0.
    cls_col = np.ones((X_scaled.shape[0], 1), dtype=np.float32)
    X_with_cls = np.concatenate([cls_col, X_scaled.astype(np.float32)], axis=1)

    return X_with_cls, scaler, feature_columns


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip_norm: float = 1.0,
    seed: int = 42,
    device: str | None = None,
) -> Tuple[SAINTClassifier, str]:
    set_global_seed(seed, deterministic=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Stratification fails if any class has too few samples. Fall back gracefully.
    unique, counts = np.unique(y, return_counts=True)
    can_stratify = len(unique) > 1 and np.all(counts >= 2)
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y if can_stratify else None,
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    train_loader = DataLoader(
        TabularDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
    )
    val_loader = DataLoader(TabularDataset(X_val, y_val), batch_size=batch_size, shuffle=False)

    model = SAINTClassifier(num_tokens=X.shape[1], num_classes=len(CLASS_NAMES)).to(device)
    class_counts = np.bincount(y_train, minlength=len(CLASS_NAMES)).astype(np.float32)
    class_counts[class_counts == 0] = 1.0
    inv_freq = 1.0 / class_counts
    class_weights = (inv_freq / inv_freq.sum()) * len(CLASS_NAMES)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_state: Dict[str, torch.Tensor] | None = None
    best_val_loss = float("inf")
    best_macro_f1 = -1.0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            train_loss += loss.item() * xb.size(0)

        model.eval()
        val_loss = 0.0
        all_preds: List[int] = []
        all_targets: List[int] = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * xb.size(0)
                preds = logits.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_targets.extend(yb.cpu().numpy().tolist())

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

        # Prefer higher macro-F1; use val loss as tie-breaker.
        if (macro_f1 > best_macro_f1) or (abs(macro_f1 - best_macro_f1) < 1e-12 and val_loss < best_val_loss):
            best_macro_f1 = macro_f1
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()
        print(
            f"Epoch {epoch + 1:03d}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | macro_f1={macro_f1:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Recompute validation predictions with the restored best checkpoint.
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(yb.cpu().numpy().tolist())

    report = classification_report(
        all_targets,
        all_preds,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    return model, report


def export_to_onnx(model: nn.Module, num_tokens: int, onnx_path: Path) -> None:
    """Export trained model to ONNX for browser deployment."""
    model.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, num_tokens, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        do_constant_folding=True,
    )


def run_pipeline(args: argparse.Namespace) -> TrainArtifacts:
    if args.combined_csv:
        X_df, y = load_combined_data(Path(args.combined_csv))
    else:
        X_df, y = load_multimodal_data(Path(args.tappy_csv), Path(args.voice_csv))

    # Align to fixed frontend schema before scaling/training.
    X_df = _align_to_expected_schema(X_df)
    X, scaler, feature_columns = preprocess_features(X_df)

    model, report = train_model(
        X,
        y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        seed=args.seed,
        device=args.device,
    )

    print("\nValidation classification report:\n")
    print(report)

    if args.model_out:
        torch.save(model.state_dict(), args.model_out)
        print(f"PyTorch checkpoint saved to: {args.model_out}")

    if args.onnx_out:
        try:
            export_to_onnx(model, num_tokens=X.shape[1], onnx_path=Path(args.onnx_out))
            print(f"\nONNX model exported to: {args.onnx_out}")
        except ModuleNotFoundError as exc:
            print(
                "\nONNX export skipped due to missing dependency. "
                "Install with: pip install onnx onnxscript"
            )
            print(f"Details: {exc}")

    if args.scaler_out:
        with open(args.scaler_out, "wb") as f:
            pickle.dump(scaler, f)
        print(f"Scaler saved to: {args.scaler_out}")

    if args.schema_out:
        schema_payload = {
            "class_names": CLASS_NAMES,
            "feature_columns": feature_columns,
            "expected_feature_columns": EXPECTED_FEATURE_COLUMNS,
            "with_cls": True,
            "input_order": ["[CLS]"] + feature_columns,
        }
        Path(args.schema_out).write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")
        print(f"Feature schema saved to: {args.schema_out}")

    return TrainArtifacts(
        model=model,
        scaler=scaler,
        feature_columns=feature_columns,
        metrics_report=report,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train SAINT multimodal tabular classifier")
    parser.add_argument("--combined_csv", type=str, default=None, help="Path to one combined CSV dataset")
    parser.add_argument("--tappy_csv", type=str, default=None, help="Path to Tappy keystroke CSV")
    parser.add_argument("--voice_csv", type=str, default=None, help="Path to UCI voice CSV")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, help="cpu/cuda; auto if omitted")
    parser.add_argument("--onnx_out", type=str, default="model.onnx")
    parser.add_argument("--model_out", type=str, default="saint_model.pt")
    parser.add_argument("--scaler_out", type=str, default="scaler.pkl")
    parser.add_argument("--schema_out", type=str, default="feature_schema.json")
    return parser


if __name__ == "__main__":
    parsed_args = build_arg_parser().parse_args()
    if not parsed_args.combined_csv and (not parsed_args.tappy_csv or not parsed_args.voice_csv):
        raise ValueError("Provide either --combined_csv OR both --tappy_csv and --voice_csv")
    run_pipeline(parsed_args)
