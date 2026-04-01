"""
Generate a controlled TRL-4 stress dataset from exported NeuroGuard samples.

Usage:
  python scripts/generate_trl4_stress_dataset.py \
    --input_csv data.csv \
    --out_csv artifacts/patent/trl4_stress_samples.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def load_index(lag_ms: pd.Series, audio_jitter_ms: pd.Series, frame_drop_rate: pd.Series) -> pd.Series:
    lag_norm = (lag_ms / 45.0).clip(lower=0.0, upper=1.0)
    audio_norm = (audio_jitter_ms / 25.0).clip(lower=0.0, upper=1.0)
    frame_norm = frame_drop_rate.clip(lower=0.0, upper=1.0)
    return (0.50 * lag_norm + 0.30 * frame_norm + 0.20 * audio_norm).clip(lower=0.0, upper=1.0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate stress variants for TRL-4 calibration evaluation.")
    p.add_argument("--input_csv", type=str, required=True, help="Base sample CSV (export from backend).")
    p.add_argument("--out_csv", type=str, default="artifacts/patent/trl4_stress_samples.csv", help="Output CSV path.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    inp = Path(args.input_csv)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(inp)
    if df.empty:
        raise ValueError("Input CSV is empty.")

    telemetry_defaults = {
        "event_loop_lag_ms": 6.0,
        "audio_callback_jitter_ms": 2.0,
        "frame_drop_rate": 0.02,
        "device_tier_score": 0.65,
        "ambient_noise_snr_db": 24.0,
    }
    for col, default in telemetry_defaults.items():
        if col not in df.columns:
            df[col] = default
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default)

    if "condition_label" not in df.columns:
        df["condition_label"] = "baseline"

    scenarios = {
        "baseline": {
            "lag_mul": 1.0,
            "jit_mul": 1.0,
            "drop_add": 0.0,
            "snr_add": 0.0,
            "device_add": 0.0,
            "hit_slope": 24.0,
            "hit_intercept": 3.0,
            "hit_r2": 0.84,
            "calibration_quality": 0.88,
        },
        "high_event_loop_lag": {
            "lag_mul": 4.0,
            "jit_mul": 1.2,
            "drop_add": 0.10,
            "snr_add": -2.0,
            "device_add": 0.0,
            "hit_slope": 30.0,
            "hit_intercept": 4.0,
            "hit_r2": 0.80,
            "calibration_quality": 0.80,
        },
        "high_audio_jitter": {
            "lag_mul": 1.3,
            "jit_mul": 3.4,
            "drop_add": 0.06,
            "snr_add": -4.5,
            "device_add": 0.0,
            "hit_slope": 28.0,
            "hit_intercept": 4.0,
            "hit_r2": 0.76,
            "calibration_quality": 0.78,
        },
        "high_frame_drop": {
            "lag_mul": 2.0,
            "jit_mul": 1.5,
            "drop_add": 0.35,
            "snr_add": -3.0,
            "device_add": -0.08,
            "hit_slope": 33.0,
            "hit_intercept": 5.0,
            "hit_r2": 0.72,
            "calibration_quality": 0.74,
        },
        "low_snr": {
            "lag_mul": 1.1,
            "jit_mul": 1.8,
            "drop_add": 0.03,
            "snr_add": -12.0,
            "device_add": 0.0,
            "hit_slope": 27.0,
            "hit_intercept": 5.0,
            "hit_r2": 0.73,
            "calibration_quality": 0.75,
        },
        "combined_stress": {
            "lag_mul": 4.2,
            "jit_mul": 3.6,
            "drop_add": 0.40,
            "snr_add": -14.0,
            "device_add": -0.15,
            "hit_slope": 36.0,
            "hit_intercept": 7.0,
            "hit_r2": 0.68,
            "calibration_quality": 0.66,
        },
    }

    rows: list[pd.DataFrame] = []
    feature_keys = ["hold_time_ms", "flight_time_ms", "jitter", "shimmer"]
    for key in feature_keys:
        if key not in df.columns:
            df[key] = 0.0
        df[key] = pd.to_numeric(df[key], errors="coerce").fillna(0.0)

    for scenario, conf in scenarios.items():
        cur = df.copy()
        noise = rng.normal(0.0, 0.06, size=len(cur))
        cur["condition_label"] = scenario
        cur["run_id"] = [f"trl4_{scenario}_{i:05d}" for i in range(len(cur))]
        cur["app_version"] = "trl4-v1"

        cur["event_loop_lag_ms"] = (cur["event_loop_lag_ms"] * conf["lag_mul"]) * (1.0 + noise * 0.2)
        cur["audio_callback_jitter_ms"] = (cur["audio_callback_jitter_ms"] * conf["jit_mul"]) * (1.0 + noise * 0.25)
        cur["frame_drop_rate"] = np.clip(cur["frame_drop_rate"] + conf["drop_add"] + noise * 0.03, 0.0, 1.0)
        cur["device_tier_score"] = np.clip(cur["device_tier_score"] + conf["device_add"] + noise * 0.02, 0.0, 1.0)
        cur["ambient_noise_snr_db"] = np.maximum(0.0, cur["ambient_noise_snr_db"] + conf["snr_add"] + noise * 1.2)

        # Mild physiological drift under stressed runtime captures.
        if scenario != "baseline":
            cur["hold_time_ms"] = np.maximum(0.0, cur["hold_time_ms"] * (1.0 + 0.04 * conf["lag_mul"]))
            cur["flight_time_ms"] = np.maximum(0.0, cur["flight_time_ms"] * (1.0 + 0.05 * conf["lag_mul"]))
            cur["jitter"] = np.maximum(0.0, cur["jitter"] * (1.0 + 0.07 * conf["jit_mul"]))
            cur["shimmer"] = np.maximum(0.0, cur["shimmer"] * (1.0 + 0.05 * conf["jit_mul"]))

        li = load_index(cur["event_loop_lag_ms"], cur["audio_callback_jitter_ms"], cur["frame_drop_rate"])
        hit_r2 = clamp01(float(conf["hit_r2"] + rng.normal(0.0, 0.03)))
        calibration_quality = clamp01(float(conf["calibration_quality"] + rng.normal(0.0, 0.04)))
        cur["hit_slope"] = float(conf["hit_slope"])
        cur["hit_intercept"] = float(conf["hit_intercept"])
        cur["hit_r2"] = hit_r2
        cur["calibration_quality_score"] = calibration_quality

        predicted_hit_ms = np.maximum(
            0.0, (cur["hit_intercept"] + cur["hit_slope"] * li) * (0.5 + 0.5 * cur["hit_r2"])
        )
        hit_pressure = (predicted_hit_ms / 45.0).clip(lower=0.0, upper=1.0)
        cur["invariance_delta"] = (0.04 + 0.17 * li + 0.12 * hit_pressure + noise * 0.02).clip(0.0, 1.0)

        if "raw_risk_score" not in cur.columns:
            proxy = (
                0.42 * (cur["jitter"].clip(lower=0.0))
                + 0.28 * (cur["shimmer"].clip(lower=0.0))
                + 0.15 * (cur["hold_time_ms"].clip(lower=0.0) / 220.0)
                + 0.15 * (cur["flight_time_ms"].clip(lower=0.0) / 260.0)
            )
            cur["raw_risk_score"] = proxy.clip(lower=0.0, upper=1.0)
        else:
            cur["raw_risk_score"] = pd.to_numeric(cur["raw_risk_score"], errors="coerce").fillna(0.0).clip(0.0, 1.0)

        correction_pressure = (0.30 * li + 0.25 * hit_pressure + 0.15 * (1.0 - cur["calibration_quality_score"])).clip(0.0, 1.0)
        cur["corrected_risk_score"] = (cur["raw_risk_score"] * (1.0 - 0.42 * correction_pressure)).clip(0.0, 1.0)
        cur["reliability_score"] = (
            1.0 - (0.52 * li + 0.22 * hit_pressure + 0.16 * cur["invariance_delta"] + 0.10 * (1.0 - cur["calibration_quality_score"]))
        ).clip(0.0, 1.0)
        cur["residual_bias_index"] = (1.0 - cur["reliability_score"]).clip(0.0, 1.0)

        decision_state = np.where(
            (cur["reliability_score"] < 0.40) | (cur["invariance_delta"] > 0.20),
            "WITHHOLD",
            np.where(
                (cur["reliability_score"] < 0.62) | (cur["invariance_delta"] > 0.12),
                "REPEAT_SESSION",
                "ACCEPT",
            ),
        )
        cur["decision_state"] = decision_state
        cur["decision_reason_codes"] = np.where(
            decision_state == "ACCEPT",
            "STABLE_SESSION",
            np.where(
                decision_state == "REPEAT_SESSION",
                "REPEAT_FOR_STABILITY|HIGH_COUNTERFACTUAL_DRIFT",
                "WITHHOLD_LOW_RELIABILITY|HIGH_COUNTERFACTUAL_DRIFT",
            ),
        )
        cur["low_confidence_reason_codes"] = cur["decision_reason_codes"]

        rows.append(cur)

    out_df = pd.concat(rows, ignore_index=True)
    out_df.to_csv(out, index=False)
    print(f"Saved TRL-4 stress dataset: {out} (rows={len(out_df)})")


if __name__ == "__main__":
    main()
