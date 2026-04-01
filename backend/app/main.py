from __future__ import annotations

import csv
import json
import math
from io import StringIO

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session

from .database import Base, SessionLocal, engine
from .models import SessionSample
from .schemas import (
    AdaptationUpdateIn,
    AdaptationUpdateOut,
    CalibrationApplyIn,
    CalibrationEstimateIn,
    CalibrationFeatureSet,
    CalibrationOut,
    ConfoundVector,
    DecisionStateType,
    DiagnosticsOut,
    FusionInferenceIn,
    FusionInferenceOut,
    FusionInferenceV2In,
    FusionInferenceV2Out,
    FusionInferenceV3In,
    FusionInferenceV3Out,
    LabelType,
    SampleIn,
    SampleOut,
    StressCalibrationApplyIn,
    StressCalibrationApplyOut,
    StressCalibrationIn,
    StressCalibrationOut,
)
from .security import get_fernet, hash_user_id

FEATURE_KEYS = [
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

TELEMETRY_KEYS = [
    "event_loop_lag_ms",
    "audio_callback_jitter_ms",
    "frame_drop_rate",
    "device_tier_score",
    "ambient_noise_snr_db",
]

CLASSES: list[LabelType] = ["Healthy", "Parkinson's", "Alzheimer's", "Fatigue"]
EPS = 1e-8
PROFILE_ADAPTATION_STATE: dict[str, dict[str, float | int]] = {}

Base.metadata.create_all(bind=engine)

app = FastAPI(title="NeuroGuard Backend", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:3000", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _encrypt_sample_payload(sample: SampleIn) -> str:
    payload = sample.model_dump(exclude={"user_id"})
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return get_fernet().encrypt(encoded).decode("utf-8")


def _decrypt_sample_payload(row: SessionSample) -> dict:
    raw = get_fernet().decrypt(row.encrypted_payload.encode("utf-8"))
    return json.loads(raw.decode("utf-8"))


def _row_to_sample_out(row: SessionSample, user_id: str) -> SampleOut:
    payload = _decrypt_sample_payload(row)
    payload["user_id"] = user_id
    payload["id"] = row.id
    payload["captured_at"] = row.captured_at
    payload["local_only"] = bool(row.local_only)
    payload["training_opt_in"] = bool(row.training_opt_in)
    return SampleOut(**payload)


@app.post("/api/v1/samples", response_model=SampleOut)
def create_sample(sample: SampleIn, db: Session = Depends(get_db)) -> SampleOut:
    try:
        obj = SessionSample(
            user_hash=hash_user_id(sample.user_id),
            encrypted_payload=_encrypt_sample_payload(sample),
            local_only=1 if sample.local_only else 0,
            training_opt_in=1 if sample.training_opt_in else 0,
        )
        db.add(obj)
        db.commit()
        db.refresh(obj)
        return _row_to_sample_out(obj, sample.user_id)
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to save sample: {type(exc).__name__}") from exc


@app.get("/api/v1/samples", response_model=list[SampleOut])
def list_samples(
    user_id: str = Query(..., min_length=8, max_length=64),
    limit: int = 200,
    db: Session = Depends(get_db),
) -> list[SampleOut]:
    rows = (
        db.query(SessionSample)
        .filter(SessionSample.user_hash == hash_user_id(user_id))
        .order_by(SessionSample.captured_at.desc())
        .limit(min(max(limit, 1), 5000))
        .all()
    )
    out: list[SampleOut] = []
    for row in rows:
        try:
            out.append(_row_to_sample_out(row, user_id))
        except Exception:
            continue
    return out


@app.get("/api/v1/samples/export.csv", response_class=PlainTextResponse)
def export_samples_csv(
    user_id: str = Query(..., min_length=8, max_length=64),
    db: Session = Depends(get_db),
) -> str:
    rows = (
        db.query(SessionSample)
        .filter(SessionSample.user_hash == hash_user_id(user_id))
        .order_by(SessionSample.captured_at.asc())
        .all()
    )

    headers = [
        *FEATURE_KEYS,
        *TELEMETRY_KEYS,
        "condition_label",
        "run_id",
        "app_version",
        "raw_risk_score",
        "corrected_risk_score",
        "reliability_score",
        "residual_bias_index",
        "low_confidence_reason_codes",
        "hit_slope",
        "hit_intercept",
        "hit_r2",
        "calibration_quality_score",
        "invariance_delta",
        "decision_state",
        "decision_reason_codes",
        "label",
        "local_only",
        "training_opt_in",
        "captured_at",
    ]

    buff = StringIO()
    writer = csv.writer(buff)
    writer.writerow(headers)

    for row in rows:
        try:
            payload = _decrypt_sample_payload(row)
            writer.writerow(
                [
                    *[payload.get(k, 0.0) for k in FEATURE_KEYS],
                    *[payload.get(k, 0.0) for k in TELEMETRY_KEYS],
                    payload.get("condition_label", "baseline"),
                    payload.get("run_id", "run_unset"),
                    payload.get("app_version", "trl4-v1"),
                    payload.get("raw_risk_score", 0.0),
                    payload.get("corrected_risk_score", 0.0),
                    payload.get("reliability_score", 0.0),
                    payload.get("residual_bias_index", 0.0),
                    payload.get("low_confidence_reason_codes", ""),
                    payload.get("hit_slope", 0.0),
                    payload.get("hit_intercept", 0.0),
                    payload.get("hit_r2", 0.0),
                    payload.get("calibration_quality_score", 0.0),
                    payload.get("invariance_delta", 0.0),
                    payload.get("decision_state", "REPEAT_SESSION"),
                    payload.get("decision_reason_codes", ""),
                    payload.get("label", "Healthy"),
                    bool(row.local_only),
                    bool(row.training_opt_in),
                    row.captured_at.isoformat(),
                ]
            )
        except Exception:
            continue

    return buff.getvalue()


@app.delete("/api/v1/samples")
def delete_samples(
    user_id: str = Query(..., min_length=8, max_length=64),
    db: Session = Depends(get_db),
) -> dict[str, int]:
    deleted = db.query(SessionSample).filter(SessionSample.user_hash == hash_user_id(user_id)).delete()
    db.commit()
    return {"deleted": deleted}


def _normalize_probs(probs: dict[LabelType, float]) -> dict[LabelType, float]:
    safe = {k: max(0.0, float(v)) for k, v in probs.items()}
    s = sum(safe.values())
    if s <= 0:
        u = 1.0 / len(safe)
        return {k: u for k in safe}
    return {k: v / s for k, v in safe.items()}


def _to_label_prob_map(raw: dict) -> dict[LabelType, float]:
    mapped: dict[LabelType, float] = {
        "Healthy": float(raw["Healthy"]),
        "Parkinson's": float(raw["Parkinson's"]),
        "Alzheimer's": float(raw["Alzheimer's"]),
        "Fatigue": float(raw["Fatigue"]),
    }
    return _normalize_probs(mapped)


def _collect_modality_items(payload: FusionInferenceIn) -> list[tuple[str, dict[LabelType, float], float]]:
    items: list[tuple[str, dict[LabelType, float], float]] = []

    if payload.keystroke_probs is not None:
        items.append(
            ("keystroke", _to_label_prob_map(payload.keystroke_probs.model_dump(by_alias=True)), payload.keystroke_weight)
        )
    if payload.voice_probs is not None:
        items.append(("voice", _to_label_prob_map(payload.voice_probs.model_dump(by_alias=True)), payload.voice_weight))
    if payload.text_probs is not None:
        items.append(("text", _to_label_prob_map(payload.text_probs.model_dump(by_alias=True)), payload.text_weight))

    return items


def _fuse_modality_items(modality_items: list[tuple[str, dict[LabelType, float], float]]) -> tuple[dict[LabelType, float], list[str]]:
    if not modality_items:
        uniform: dict[LabelType, float] = {
            "Healthy": 0.25,
            "Parkinson's": 0.25,
            "Alzheimer's": 0.25,
            "Fatigue": 0.25,
        }
        return uniform, []

    total_w = sum(max(0.0, w) for _, _, w in modality_items)
    if total_w <= 0:
        total_w = float(len(modality_items))
        modality_items = [(name, probs, 1.0) for name, probs, _ in modality_items]

    log_scores = {c: 0.0 for c in CLASSES}
    for _, probs, weight in modality_items:
        wn = max(0.0, weight) / total_w
        for c in CLASSES:
            log_scores[c] += wn * math.log(max(EPS, probs[c]))

    max_log = max(log_scores.values())
    exp_scores = {c: math.exp(log_scores[c] - max_log) for c in CLASSES}
    fused = _normalize_probs(exp_scores)
    return fused, [name for name, _, _ in modality_items]


def _confidence_bundle(fused: dict[LabelType, float]) -> tuple[LabelType, float, float, tuple[float, float]]:
    predicted = max(CLASSES, key=lambda c: fused[c])
    risk_score = 1.0 - fused["Healthy"]

    entropy = -sum(p * math.log(max(EPS, p)) for p in fused.values())
    max_entropy = math.log(len(CLASSES))
    conformal_confidence = 1.0 - (entropy / max_entropy if max_entropy > 0 else 1.0)
    conformal_confidence = clamp01(conformal_confidence)

    center = fused[predicted]
    width = 0.5 * (1.0 - conformal_confidence)
    hdi = (max(0.0, center - width), min(1.0, center + width))
    return predicted, risk_score, conformal_confidence, hdi


def _build_confound_vector(
    event_loop_lag_ms: float,
    audio_callback_jitter_ms: float,
    frame_drop_rate: float,
    device_tier_score: float,
    ambient_noise_snr_db: float,
) -> ConfoundVector:
    event_loop_pressure = clamp01(event_loop_lag_ms / 45.0)
    audio_pressure = clamp01(audio_callback_jitter_ms / 25.0)
    frame_pressure = clamp01(frame_drop_rate)
    device_pressure = clamp01(1.0 - device_tier_score)
    noise_pressure = clamp01((18.0 - ambient_noise_snr_db) / 18.0)
    total_pressure = clamp01(
        0.30 * event_loop_pressure
        + 0.25 * audio_pressure
        + 0.20 * frame_pressure
        + 0.10 * device_pressure
        + 0.15 * noise_pressure
    )
    return ConfoundVector(
        event_loop_pressure=event_loop_pressure,
        audio_pressure=audio_pressure,
        frame_pressure=frame_pressure,
        device_pressure=device_pressure,
        noise_pressure=noise_pressure,
        total_pressure=total_pressure,
    )


def _load_index_from_telemetry(
    event_loop_lag_ms: float,
    audio_callback_jitter_ms: float,
    frame_drop_rate: float,
) -> float:
    lag_norm = clamp01(event_loop_lag_ms / 45.0)
    audio_norm = clamp01(audio_callback_jitter_ms / 25.0)
    return clamp01(0.50 * lag_norm + 0.30 * clamp01(frame_drop_rate) + 0.20 * audio_norm)


def _robust_linear_fit(x_values: list[float], y_values: list[float]) -> tuple[float, float, float]:
    if not x_values or not y_values or len(x_values) != len(y_values):
        return 0.0, 0.0, 0.0

    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    if x.shape[0] < 2:
        baseline = float(y.mean()) if y.size > 0 else 0.0
        return 0.0, baseline, 0.0

    a = np.vstack([x, np.ones_like(x)]).T
    try:
        coeff = np.linalg.lstsq(a, y, rcond=None)[0]
        slope = float(coeff[0])
        intercept = float(coeff[1])
    except Exception:
        slope = 0.0
        intercept = float(y.mean())

    # Lightweight robust regression (IRLS with Cauchy-like weights).
    for _ in range(4):
        pred = slope * x + intercept
        residual = y - pred
        mad = float(np.median(np.abs(residual))) + 1e-6
        scale = 1.4826 * mad + 1e-6
        u = residual / (2.5 * scale)
        weights = 1.0 / (1.0 + u * u)
        aw = a * np.sqrt(weights)[:, None]
        yw = y * np.sqrt(weights)
        try:
            coeff = np.linalg.lstsq(aw, yw, rcond=None)[0]
            slope = float(coeff[0])
            intercept = float(coeff[1])
        except Exception:
            break

    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + EPS
    r2 = clamp01(1.0 - ss_res / ss_tot)
    return slope, intercept, r2


def _hit_predicted_variance_ms(
    hit_slope: float,
    hit_intercept: float,
    load_index: float,
    hit_r2: float,
) -> float:
    raw = max(0.0, hit_slope * load_index + hit_intercept)
    quality = 0.5 + 0.5 * clamp01(hit_r2)
    return max(0.0, raw * quality)


def _hit_pressure(predicted_hit_variance_ms: float) -> float:
    return clamp01(predicted_hit_variance_ms / 45.0)


def _augment_artifact_with_hit(name: str, artifact: float, hit_pressure: float) -> float:
    if name == "keystroke":
        return clamp01(artifact + 0.45 * hit_pressure)
    if name == "voice":
        return clamp01(artifact + 0.30 * hit_pressure)
    return clamp01(artifact + 0.20 * hit_pressure)


def _apply_hit_feature_calibration(feature_map: dict[str, float], hit_pressure: float) -> dict[str, float]:
    corrected = dict(feature_map)
    corrected["hold_time_ms"] = max(0.0, corrected.get("hold_time_ms", 0.0) * (1.0 - 0.22 * hit_pressure))
    corrected["flight_time_ms"] = max(0.0, corrected.get("flight_time_ms", 0.0) * (1.0 - 0.26 * hit_pressure))
    corrected["jitter"] = max(0.0, corrected.get("jitter", 0.0) * (1.0 - 0.18 * hit_pressure))
    corrected["shimmer"] = max(0.0, corrected.get("shimmer", 0.0) * (1.0 - 0.14 * hit_pressure))
    return corrected


def _counterfactual_confound(confound: ConfoundVector, canonical_load: float) -> ConfoundVector:
    event_loop_pressure = clamp01(canonical_load)
    audio_pressure = clamp01(0.82 * canonical_load + 0.18 * confound.audio_pressure)
    frame_pressure = clamp01(0.66 * canonical_load + 0.34 * confound.frame_pressure)
    device_pressure = confound.device_pressure
    noise_pressure = confound.noise_pressure
    total_pressure = clamp01(
        0.30 * event_loop_pressure
        + 0.25 * audio_pressure
        + 0.20 * frame_pressure
        + 0.10 * device_pressure
        + 0.15 * noise_pressure
    )
    return ConfoundVector(
        event_loop_pressure=event_loop_pressure,
        audio_pressure=audio_pressure,
        frame_pressure=frame_pressure,
        device_pressure=device_pressure,
        noise_pressure=noise_pressure,
        total_pressure=total_pressure,
    )


def _decision_contract(
    base_reliability: float,
    invariance_delta: float,
    calibration_quality_score: float,
    reason_codes: list[str],
) -> tuple[float, float, DecisionStateType, list[str]]:
    invariance_penalty = clamp01(invariance_delta / 0.35)
    reliability_score = clamp01(
        0.62 * base_reliability + 0.20 * (1.0 - invariance_penalty) + 0.18 * clamp01(calibration_quality_score)
    )
    residual_bias_index = clamp01(1.0 - reliability_score)
    codes = list(reason_codes)

    if invariance_delta > 0.12:
        codes.append("HIGH_COUNTERFACTUAL_DRIFT")
    if calibration_quality_score < 0.45:
        codes.append("CALIBRATION_QUALITY_LOW")

    if reliability_score < 0.40 or invariance_delta > 0.20:
        codes.append("WITHHOLD_LOW_RELIABILITY")
        state: DecisionStateType = "WITHHOLD"
    elif reliability_score < 0.62 or invariance_delta > 0.12:
        codes.append("REPEAT_FOR_STABILITY")
        state = "REPEAT_SESSION"
    else:
        state = "ACCEPT"

    return reliability_score, residual_bias_index, state, list(dict.fromkeys(codes))


def _adaptation_health_score(reliability: float, invariance_delta: float, calibration_quality: float) -> float:
    return clamp01(0.45 * reliability + 0.35 * (1.0 - invariance_delta) + 0.20 * calibration_quality)


def _should_apply_adaptation(
    decision_state: DecisionStateType,
    reliability_score: float,
    invariance_delta: float,
    calibration_quality_score: float,
) -> bool:
    return bool(
        decision_state == "ACCEPT"
        and reliability_score >= 0.62
        and invariance_delta <= 0.12
        and calibration_quality_score >= 0.50
    )


def _reliability_from_confound(confound: ConfoundVector) -> tuple[float, float, list[str]]:
    residual_bias_index = clamp01(0.65 * confound.total_pressure + 0.35 * max(confound.event_loop_pressure, confound.audio_pressure))
    reliability_score = clamp01(1.0 - residual_bias_index)
    codes: list[str] = []

    if confound.event_loop_pressure > 0.45:
        codes.append("HIGH_EVENT_LOOP_LAG")
    if confound.audio_pressure > 0.45:
        codes.append("AUDIO_CALLBACK_JITTER_HIGH")
    if confound.frame_pressure > 0.4:
        codes.append("FRAME_DROP_ELEVATED")
    if confound.noise_pressure > 0.45:
        codes.append("LOW_AUDIO_SNR")
    if confound.device_pressure > 0.55:
        codes.append("LOW_DEVICE_TIER")
    if reliability_score < 0.45:
        codes.append("LOW_RUNTIME_RELIABILITY")

    return reliability_score, residual_bias_index, codes


def _feature_set_to_map(features: CalibrationFeatureSet) -> dict[str, float]:
    data = features.model_dump()
    return {k: float(data.get(k, 0.0)) for k in FEATURE_KEYS}


def _map_to_feature_set(values: dict[str, float]) -> CalibrationFeatureSet:
    payload = {k: float(values.get(k, 0.0)) for k in FEATURE_KEYS}
    return CalibrationFeatureSet(**payload)


def _apply_feature_calibration(feature_map: dict[str, float], confound: ConfoundVector) -> dict[str, float]:
    corrected = dict(feature_map)

    corrected["hold_time_ms"] = max(
        0.0,
        feature_map.get("hold_time_ms", 0.0) * (1.0 - 0.16 * confound.event_loop_pressure - 0.08 * confound.frame_pressure),
    )
    corrected["flight_time_ms"] = max(
        0.0,
        feature_map.get("flight_time_ms", 0.0) * (1.0 - 0.20 * confound.event_loop_pressure - 0.10 * confound.frame_pressure),
    )
    corrected["jitter"] = max(
        0.0,
        feature_map.get("jitter", 0.0)
        * (1.0 - 0.35 * confound.audio_pressure - 0.20 * confound.noise_pressure - 0.10 * confound.event_loop_pressure),
    )
    corrected["shimmer"] = max(
        0.0,
        feature_map.get("shimmer", 0.0)
        * (1.0 - 0.28 * confound.audio_pressure - 0.22 * confound.noise_pressure - 0.06 * confound.event_loop_pressure),
    )

    mfcc_scale = max(0.75, 1.0 - 0.08 * confound.noise_pressure - 0.04 * confound.audio_pressure)
    for idx in range(1, 14):
        key = f"mfcc_{idx}"
        corrected[key] = feature_map.get(key, 0.0) * mfcc_scale

    return corrected


def _artifact_score_for_modality(name: str, confound: ConfoundVector) -> float:
    if name == "keystroke":
        return clamp01(
            0.55 * confound.event_loop_pressure + 0.25 * confound.frame_pressure + 0.20 * confound.device_pressure
        )
    if name == "voice":
        return clamp01(0.45 * confound.audio_pressure + 0.35 * confound.noise_pressure + 0.20 * confound.event_loop_pressure)
    return clamp01(0.45 * confound.event_loop_pressure + 0.30 * confound.device_pressure + 0.25 * confound.frame_pressure)


def _debias_probs_for_artifact(probs: dict[LabelType, float], artifact: float) -> dict[LabelType, float]:
    adjusted = dict(probs)
    if artifact <= 0:
        return _normalize_probs(adjusted)

    parkinson_shift = min(adjusted["Parkinson's"] * 0.40, 0.22 * artifact)
    fatigue_shift = min(adjusted["Fatigue"] * 0.35, 0.18 * artifact)

    adjusted["Parkinson's"] = max(0.0, adjusted["Parkinson's"] - parkinson_shift)
    adjusted["Fatigue"] = max(0.0, adjusted["Fatigue"] - fatigue_shift)
    adjusted["Healthy"] = adjusted["Healthy"] + 0.72 * parkinson_shift + 0.62 * fatigue_shift
    adjusted["Alzheimer's"] = adjusted["Alzheimer's"] + 0.28 * parkinson_shift + 0.38 * fatigue_shift
    return _normalize_probs(adjusted)


def _extract_feature_matrix(rows: list[SessionSample]) -> np.ndarray:
    keys = [*FEATURE_KEYS, *TELEMETRY_KEYS]
    out: list[list[float]] = []
    for row in rows:
        try:
            payload = _decrypt_sample_payload(row)
            out.append([float(payload.get(k, 0.0)) for k in keys])
        except Exception:
            continue
    if not out:
        return np.zeros((0, len(keys)), dtype=np.float64)
    return np.array(out, dtype=np.float64)


def _ks_p_value_approx(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 1.0
    sa = np.sort(a.astype(np.float64))
    sb = np.sort(b.astype(np.float64))
    x = np.sort(np.concatenate([sa, sb]))
    cdf_a = np.searchsorted(sa, x, side="right") / len(sa)
    cdf_b = np.searchsorted(sb, x, side="right") / len(sb)
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    en = math.sqrt((len(sa) * len(sb)) / (len(sa) + len(sb)))
    p = 2.0 * math.exp(-2.0 * (en * d) ** 2)
    return max(0.0, min(1.0, p))


def _hotelling_proxy_p_value(baseline: np.ndarray, recent: np.ndarray) -> float:
    if baseline.shape[0] < 3 or recent.shape[0] < 2:
        return 1.0
    mu0 = baseline.mean(axis=0)
    mu1 = recent.mean(axis=0)
    delta = (mu1 - mu0).reshape(-1, 1)

    cov = np.cov(baseline.T)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    cov = cov + np.eye(cov.shape[0], dtype=np.float64) * 1e-6
    try:
        inv = np.linalg.pinv(cov)
        t2 = float((delta.T @ inv @ delta)[0, 0])
    except Exception:
        return 0.5

    p = math.exp(-0.5 * max(t2, 0.0))
    return max(0.0, min(1.0, p))


@app.post("/api/v1/calibration/estimate", response_model=CalibrationOut)
def calibration_estimate(payload: CalibrationEstimateIn) -> CalibrationOut:
    confound = _build_confound_vector(
        event_loop_lag_ms=payload.event_loop_lag_ms,
        audio_callback_jitter_ms=payload.audio_callback_jitter_ms,
        frame_drop_rate=payload.frame_drop_rate,
        device_tier_score=payload.device_tier_score,
        ambient_noise_snr_db=payload.ambient_noise_snr_db,
    )
    feature_map = _feature_set_to_map(payload)
    corrected = _apply_feature_calibration(feature_map, confound)
    reliability_score, residual_bias_index, codes = _reliability_from_confound(confound)
    return CalibrationOut(
        corrected_features=_map_to_feature_set(corrected),
        confound_vector=confound,
        reliability_score=reliability_score,
        residual_bias_index=residual_bias_index,
        low_confidence_reason_codes=codes,
    )


@app.post("/api/v1/calibration/apply", response_model=CalibrationOut)
def calibration_apply(payload: CalibrationApplyIn) -> CalibrationOut:
    feature_map = _feature_set_to_map(payload.features)
    corrected = _apply_feature_calibration(feature_map, payload.confound_vector)
    reliability_score, residual_bias_index, codes = _reliability_from_confound(payload.confound_vector)
    return CalibrationOut(
        corrected_features=_map_to_feature_set(corrected),
        confound_vector=payload.confound_vector,
        reliability_score=reliability_score,
        residual_bias_index=residual_bias_index,
        low_confidence_reason_codes=codes,
    )


@app.post("/api/v1/calibration/stress/fit", response_model=StressCalibrationOut)
def calibration_stress_fit(payload: StressCalibrationIn) -> StressCalibrationOut:
    load_index: list[float] = []
    tapping_variance: list[float] = []
    baseline_points: list[float] = []

    for point in payload.probe_points:
        current_load = _load_index_from_telemetry(
            event_loop_lag_ms=point.event_loop_lag_ms,
            audio_callback_jitter_ms=point.audio_callback_jitter_ms,
            frame_drop_rate=point.frame_drop_rate,
        )
        load_index.append(current_load)
        tapping_variance.append(max(0.0, float(point.tapping_variance_ms)))
        if point.stage == "baseline":
            baseline_points.append(current_load)

    if len(load_index) < 6:
        raise HTTPException(status_code=400, detail="At least 6 probe points are required for stress calibration.")

    hit_slope, hit_intercept, hit_r2 = _robust_linear_fit(load_index, tapping_variance)
    baseline_load = float(np.mean(baseline_points)) if baseline_points else float(np.percentile(load_index, 20))
    peak_load = float(np.percentile(load_index, 95))
    load_span = clamp01(max(0.0, peak_load - baseline_load))
    sample_term = clamp01(len(load_index) / 40.0)
    calibration_quality_score = clamp01(0.45 * hit_r2 + 0.35 * load_span + 0.20 * sample_term)
    if peak_load < 0.30:
        calibration_quality_score = clamp01(calibration_quality_score * 0.75)

    return StressCalibrationOut(
        hit_slope=hit_slope,
        hit_intercept=hit_intercept,
        hit_r2=hit_r2,
        calibration_quality_score=calibration_quality_score,
        baseline_load_index=clamp01(baseline_load),
        peak_load_index=clamp01(peak_load),
        sample_count=len(load_index),
    )


@app.post("/api/v1/calibration/stress/apply", response_model=StressCalibrationApplyOut)
def calibration_stress_apply(payload: StressCalibrationApplyIn) -> StressCalibrationApplyOut:
    telemetry = payload.telemetry
    confound = _build_confound_vector(
        event_loop_lag_ms=telemetry.event_loop_lag_ms,
        audio_callback_jitter_ms=telemetry.audio_callback_jitter_ms,
        frame_drop_rate=telemetry.frame_drop_rate,
        device_tier_score=telemetry.device_tier_score,
        ambient_noise_snr_db=telemetry.ambient_noise_snr_db,
    )
    feature_map = _feature_set_to_map(payload.features)
    corrected = _apply_feature_calibration(feature_map, confound)

    current_load_index = _load_index_from_telemetry(
        event_loop_lag_ms=telemetry.event_loop_lag_ms,
        audio_callback_jitter_ms=telemetry.audio_callback_jitter_ms,
        frame_drop_rate=telemetry.frame_drop_rate,
    )
    predicted_hit_variance_ms = _hit_predicted_variance_ms(
        hit_slope=payload.hit_slope,
        hit_intercept=payload.hit_intercept,
        load_index=current_load_index,
        hit_r2=payload.hit_r2,
    )
    hit_pressure = _hit_pressure(predicted_hit_variance_ms)
    corrected = _apply_hit_feature_calibration(corrected, hit_pressure)

    reliability_score, residual_bias_index, reason_codes = _reliability_from_confound(confound)
    reliability_score = clamp01(0.76 * reliability_score + 0.24 * payload.calibration_quality_score)
    residual_bias_index = clamp01(1.0 - reliability_score)

    if hit_pressure > 0.55:
        reason_codes.append("HIT_VARIANCE_HIGH")
    if payload.hit_r2 < 0.35:
        reason_codes.append("CALIBRATION_MODEL_WEAK")
    if payload.calibration_quality_score < 0.45:
        reason_codes.append("CALIBRATION_QUALITY_LOW")

    return StressCalibrationApplyOut(
        corrected_features=_map_to_feature_set(corrected),
        confound_vector=confound,
        current_load_index=current_load_index,
        predicted_hit_variance_ms=predicted_hit_variance_ms,
        reliability_score=reliability_score,
        residual_bias_index=residual_bias_index,
        low_confidence_reason_codes=list(dict.fromkeys(reason_codes)),
    )


@app.post("/api/v1/fusion/infer", response_model=FusionInferenceOut)
def fusion_infer(payload: FusionInferenceIn) -> FusionInferenceOut:
    modality_items = _collect_modality_items(payload)
    fused, used_modalities = _fuse_modality_items(modality_items)
    predicted, risk_score, conformal_confidence, hdi = _confidence_bundle(fused)
    return FusionInferenceOut(
        fused_probabilities=fused,
        predicted_class=predicted,
        risk_score=risk_score,
        conformal_confidence=conformal_confidence,
        hdi_95=hdi,
        used_modalities=used_modalities,
    )


@app.post("/api/v1/fusion/infer_v2", response_model=FusionInferenceV2Out)
def fusion_infer_v2(payload: FusionInferenceV2In) -> FusionInferenceV2Out:
    confound = _build_confound_vector(
        event_loop_lag_ms=payload.event_loop_lag_ms,
        audio_callback_jitter_ms=payload.audio_callback_jitter_ms,
        frame_drop_rate=payload.frame_drop_rate,
        device_tier_score=payload.device_tier_score,
        ambient_noise_snr_db=payload.ambient_noise_snr_db,
    )
    reliability_score, residual_bias_index, reason_codes = _reliability_from_confound(confound)

    raw_items = _collect_modality_items(payload)
    raw_fused, used_modalities = _fuse_modality_items(raw_items)
    _, raw_risk_score, _, _ = _confidence_bundle(raw_fused)

    corrected_items: list[tuple[str, dict[LabelType, float], float]] = []
    for name, probs, weight in raw_items:
        artifact_score = _artifact_score_for_modality(name, confound)
        corrected_probs = _debias_probs_for_artifact(probs, artifact_score)
        corrected_weight = max(0.1, weight * (1.0 - 0.55 * artifact_score))
        corrected_items.append((name, corrected_probs, corrected_weight))

    corrected_fused, _ = _fuse_modality_items(corrected_items)
    predicted, corrected_risk_score, conformal_confidence, hdi = _confidence_bundle(corrected_fused)

    if corrected_risk_score + 0.08 < raw_risk_score:
        reason_codes.append("CALIBRATION_REDUCED_ARTIFACT_RISK")
    if reliability_score < 0.45 and corrected_risk_score > 0.55:
        reason_codes.append("FLAG_FOR_REPEAT_SESSION")

    deduped_codes = list(dict.fromkeys(reason_codes))
    return FusionInferenceV2Out(
        raw_fused_probabilities=raw_fused,
        fused_probabilities=corrected_fused,
        predicted_class=predicted,
        raw_risk_score=raw_risk_score,
        corrected_risk_score=corrected_risk_score,
        reliability_score=reliability_score,
        residual_bias_index=residual_bias_index,
        low_confidence_reason_codes=deduped_codes,
        conformal_confidence=conformal_confidence,
        hdi_95=hdi,
        used_modalities=used_modalities,
        confound_vector=confound,
    )


@app.post("/api/v1/fusion/infer_v3", response_model=FusionInferenceV3Out)
def fusion_infer_v3(payload: FusionInferenceV3In) -> FusionInferenceV3Out:
    confound = _build_confound_vector(
        event_loop_lag_ms=payload.event_loop_lag_ms,
        audio_callback_jitter_ms=payload.audio_callback_jitter_ms,
        frame_drop_rate=payload.frame_drop_rate,
        device_tier_score=payload.device_tier_score,
        ambient_noise_snr_db=payload.ambient_noise_snr_db,
    )
    base_reliability, _, reason_codes = _reliability_from_confound(confound)

    raw_items = _collect_modality_items(payload)
    raw_fused, used_modalities = _fuse_modality_items(raw_items)
    _, raw_risk_score, _, _ = _confidence_bundle(raw_fused)

    load_index = _load_index_from_telemetry(
        event_loop_lag_ms=payload.event_loop_lag_ms,
        audio_callback_jitter_ms=payload.audio_callback_jitter_ms,
        frame_drop_rate=payload.frame_drop_rate,
    )
    predicted_hit_variance_ms = _hit_predicted_variance_ms(
        hit_slope=payload.hit_slope,
        hit_intercept=payload.hit_intercept,
        load_index=load_index,
        hit_r2=payload.hit_r2,
    )
    hit_pressure = _hit_pressure(predicted_hit_variance_ms)
    if hit_pressure > 0.45:
        reason_codes.append("HIT_ARTIFACT_PRESSURE_HIGH")
    if payload.hit_r2 < 0.35:
        reason_codes.append("CALIBRATION_MODEL_WEAK")

    corrected_items: list[tuple[str, dict[LabelType, float], float]] = []
    for name, probs, weight in raw_items:
        artifact_score = _artifact_score_for_modality(name, confound)
        artifact_score = _augment_artifact_with_hit(name, artifact_score, hit_pressure)
        corrected_probs = _debias_probs_for_artifact(probs, artifact_score)
        corrected_weight = max(0.1, weight * (1.0 - 0.55 * artifact_score))
        corrected_items.append((name, corrected_probs, corrected_weight))

    corrected_fused, _ = _fuse_modality_items(corrected_items)
    predicted, corrected_risk_score, conformal_confidence, hdi = _confidence_bundle(corrected_fused)
    if corrected_risk_score + 0.08 < raw_risk_score:
        reason_codes.append("CALIBRATION_REDUCED_ARTIFACT_RISK")

    canonical_loads = [0.2, 0.5, 0.8]
    counterfactual_risks: list[float] = []
    for canonical_load in canonical_loads:
        cf_confound = _counterfactual_confound(confound, canonical_load)
        cf_predicted_hit = _hit_predicted_variance_ms(
            hit_slope=payload.hit_slope,
            hit_intercept=payload.hit_intercept,
            load_index=canonical_load,
            hit_r2=payload.hit_r2,
        )
        cf_hit_pressure = _hit_pressure(cf_predicted_hit)
        cf_items: list[tuple[str, dict[LabelType, float], float]] = []
        for name, probs, weight in raw_items:
            artifact_score = _artifact_score_for_modality(name, cf_confound)
            artifact_score = _augment_artifact_with_hit(name, artifact_score, cf_hit_pressure)
            cf_probs = _debias_probs_for_artifact(probs, artifact_score)
            cf_weight = max(0.1, weight * (1.0 - 0.55 * artifact_score))
            cf_items.append((name, cf_probs, cf_weight))
        cf_fused, _ = _fuse_modality_items(cf_items)
        _, cf_risk_score, _, _ = _confidence_bundle(cf_fused)
        counterfactual_risks.append(cf_risk_score)

    invariance_delta = 0.0
    if counterfactual_risks:
        invariance_delta = clamp01(max(counterfactual_risks) - min(counterfactual_risks))

    reliability_score, residual_bias_index, decision_state, decision_reason_codes = _decision_contract(
        base_reliability=base_reliability,
        invariance_delta=invariance_delta,
        calibration_quality_score=payload.calibration_quality_score,
        reason_codes=reason_codes,
    )
    if reliability_score < 0.45 and corrected_risk_score > 0.55:
        decision_reason_codes = list(dict.fromkeys([*decision_reason_codes, "FLAG_FOR_REPEAT_SESSION"]))

    return FusionInferenceV3Out(
        raw_fused_probabilities=raw_fused,
        fused_probabilities=corrected_fused,
        predicted_class=predicted,
        raw_risk_score=raw_risk_score,
        corrected_risk_score=corrected_risk_score,
        reliability_score=reliability_score,
        residual_bias_index=residual_bias_index,
        low_confidence_reason_codes=decision_reason_codes,
        conformal_confidence=conformal_confidence,
        hdi_95=hdi,
        used_modalities=used_modalities,
        confound_vector=confound,
        hit_slope=payload.hit_slope,
        hit_intercept=payload.hit_intercept,
        hit_r2=payload.hit_r2,
        calibration_quality_score=payload.calibration_quality_score,
        invariance_delta=invariance_delta,
        decision_state=decision_state,
        decision_reason_codes=decision_reason_codes,
    )


@app.post("/api/v1/adaptation/update", response_model=AdaptationUpdateOut)
def adaptation_update(payload: AdaptationUpdateIn) -> AdaptationUpdateOut:
    user_hash = hash_user_id(payload.user_id)
    state = PROFILE_ADAPTATION_STATE.get(user_hash)
    if state is None:
        state = {
            "baseline_risk": float(payload.corrected_risk_score),
            "adaptation_radius": 0.05,
            "last_health_score": _adaptation_health_score(
                payload.reliability_score, payload.invariance_delta, payload.calibration_quality_score
            ),
            "profile_version": 1,
            "rollback_count": 0,
        }
        PROFILE_ADAPTATION_STATE[user_hash] = state

    baseline_risk = clamp01(float(state.get("baseline_risk", payload.corrected_risk_score)))
    adaptation_radius = max(0.01, min(0.10, float(state.get("adaptation_radius", 0.05))))
    prev_health = clamp01(float(state.get("last_health_score", 0.5)))
    profile_version = int(state.get("profile_version", 1))
    rollback_count = int(state.get("rollback_count", 0))

    current_health = _adaptation_health_score(
        payload.reliability_score, payload.invariance_delta, payload.calibration_quality_score
    )
    apply_ok = _should_apply_adaptation(
        decision_state=payload.decision_state,
        reliability_score=payload.reliability_score,
        invariance_delta=payload.invariance_delta,
        calibration_quality_score=payload.calibration_quality_score,
    )

    reason_codes: list[str] = []
    rollback_triggered = False
    adaptation_applied = False
    bounded_delta = 0.0
    candidate_baseline = baseline_risk

    if apply_ok:
        raw_delta = payload.corrected_risk_score - baseline_risk
        bounded_delta = max(-adaptation_radius, min(adaptation_radius, raw_delta))
        candidate_baseline = clamp01(baseline_risk + 0.35 * bounded_delta)
        adaptation_applied = True
        reason_codes.append("BOUNDED_UPDATE_APPLIED")
    else:
        reason_codes.append("ADAPTATION_LOCKED_BY_SAFETY_GATE")

    if (
        payload.decision_state == "WITHHOLD"
        or payload.reliability_score < 0.45
        or payload.invariance_delta > 0.20
        or current_health + 0.08 < prev_health
    ):
        rollback_triggered = adaptation_applied
        if rollback_triggered:
            reason_codes.append("ROLLBACK_TRIGGERED")
        candidate_baseline = baseline_risk
        adaptation_radius = max(0.01, adaptation_radius * 0.80)
        rollback_count += 1
    elif adaptation_applied:
        adaptation_radius = min(0.10, adaptation_radius * 1.04)

    if payload.decision_state == "WITHHOLD":
        safety_state = "LOCKED"
    elif payload.decision_state == "REPEAT_SESSION" or not adaptation_applied:
        safety_state = "GUARDED"
    else:
        safety_state = "ADAPTED"

    profile_version += 1
    state["baseline_risk"] = float(candidate_baseline)
    state["adaptation_radius"] = float(adaptation_radius)
    state["last_health_score"] = float(current_health)
    state["profile_version"] = profile_version
    state["rollback_count"] = rollback_count
    PROFILE_ADAPTATION_STATE[user_hash] = state

    return AdaptationUpdateOut(
        adaptation_applied=adaptation_applied and not rollback_triggered,
        rollback_triggered=rollback_triggered,
        profile_version=profile_version,
        rollback_count=rollback_count,
        previous_baseline_risk=baseline_risk,
        adapted_baseline_risk=candidate_baseline,
        bounded_update_delta=bounded_delta,
        adaptation_radius=adaptation_radius,
        safety_state=safety_state,
        reason_codes=list(dict.fromkeys([*reason_codes, *payload.low_confidence_reason_codes])),
    )


@app.get("/api/v1/diagnostics", response_model=DiagnosticsOut)
def diagnostics(
    user_id: str = Query(..., min_length=8, max_length=64),
    limit: int = Query(800, ge=20, le=5000),
    db: Session = Depends(get_db),
) -> DiagnosticsOut:
    rows = (
        db.query(SessionSample)
        .filter(SessionSample.user_hash == hash_user_id(user_id))
        .order_by(SessionSample.captured_at.asc())
        .limit(limit)
        .all()
    )

    x = _extract_feature_matrix(rows)
    n = int(x.shape[0])
    if n < 6:
        return DiagnosticsOut(
            user_id=user_id,
            sample_count=n,
            ks_p_value=1.0,
            hotelling_p_value=1.0,
            baseline_count=0,
            recent_count=0,
        )

    split = max(3, int(round(n * 0.7)))
    split = min(split, n - 3)
    baseline = x[:split]
    recent = x[split:]

    ks_vals = []
    for idx in [0, 1, 2, 3]:
        ks_vals.append(_ks_p_value_approx(baseline[:, idx], recent[:, idx]))
    ks_p = float(min(ks_vals)) if ks_vals else 1.0
    hotelling_p = _hotelling_proxy_p_value(baseline, recent)

    return DiagnosticsOut(
        user_id=user_id,
        sample_count=n,
        ks_p_value=max(0.0, min(1.0, ks_p)),
        hotelling_p_value=max(0.0, min(1.0, hotelling_p)),
        baseline_count=int(baseline.shape[0]),
        recent_count=int(recent.shape[0]),
    )
