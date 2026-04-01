from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


LabelType = Literal["Healthy", "Parkinson's", "Alzheimer's", "Fatigue"]
DecisionStateType = Literal["ACCEPT", "REPEAT_SESSION", "WITHHOLD"]


class RuntimeTelemetry(BaseModel):
    event_loop_lag_ms: float = Field(default=0.0, ge=0.0)
    audio_callback_jitter_ms: float = Field(default=0.0, ge=0.0)
    frame_drop_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    device_tier_score: float = Field(default=0.5, ge=0.0, le=1.0)
    ambient_noise_snr_db: float = Field(default=20.0, ge=0.0)


class CalibrationFeatureSet(BaseModel):
    hold_time_ms: float = Field(default=0.0)
    flight_time_ms: float = Field(default=0.0)
    jitter: float = Field(default=0.0)
    shimmer: float = Field(default=0.0)

    mfcc_1: float = 0.0
    mfcc_2: float = 0.0
    mfcc_3: float = 0.0
    mfcc_4: float = 0.0
    mfcc_5: float = 0.0
    mfcc_6: float = 0.0
    mfcc_7: float = 0.0
    mfcc_8: float = 0.0
    mfcc_9: float = 0.0
    mfcc_10: float = 0.0
    mfcc_11: float = 0.0
    mfcc_12: float = 0.0
    mfcc_13: float = 0.0


class SampleIn(CalibrationFeatureSet, RuntimeTelemetry):
    user_id: str = Field(min_length=8, max_length=64)
    label: LabelType
    local_only: bool = True
    training_opt_in: bool = False
    condition_label: str = Field(default="baseline", min_length=1, max_length=64)
    run_id: str = Field(default="run_unset", min_length=3, max_length=128)
    app_version: str = Field(default="trl4-v1", min_length=1, max_length=64)
    raw_risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    corrected_risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    reliability_score: float = Field(default=0.0, ge=0.0, le=1.0)
    residual_bias_index: float = Field(default=0.0, ge=0.0, le=1.0)
    low_confidence_reason_codes: str = Field(default="", max_length=512)
    hit_slope: float = Field(default=0.0)
    hit_intercept: float = Field(default=0.0)
    hit_r2: float = Field(default=0.0, ge=0.0, le=1.0)
    calibration_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    invariance_delta: float = Field(default=0.0, ge=0.0, le=1.0)
    decision_state: DecisionStateType = "REPEAT_SESSION"
    decision_reason_codes: str = Field(default="", max_length=512)


class SampleOut(SampleIn):
    id: int
    captured_at: datetime

    class Config:
        from_attributes = True


class ClassProbabilities(BaseModel):
    Healthy: float = Field(ge=0.0, le=1.0)
    Parkinson_s: float = Field(alias="Parkinson's", ge=0.0, le=1.0)
    Alzheimer_s: float = Field(alias="Alzheimer's", ge=0.0, le=1.0)
    Fatigue: float = Field(ge=0.0, le=1.0)

    class Config:
        populate_by_name = True


class FusionInferenceIn(BaseModel):
    """
    Input to probabilistic fusion endpoint.
    Each modality can be omitted if unavailable in a given session.
    """

    keystroke_probs: ClassProbabilities | None = None
    voice_probs: ClassProbabilities | None = None
    text_probs: ClassProbabilities | None = None

    # Optional custom weights; backend normalizes only across provided modalities.
    keystroke_weight: float = Field(default=0.38, ge=0.0, le=1.0)
    voice_weight: float = Field(default=0.37, ge=0.0, le=1.0)
    text_weight: float = Field(default=0.25, ge=0.0, le=1.0)


class ConfoundVector(BaseModel):
    event_loop_pressure: float = Field(ge=0.0, le=1.0)
    audio_pressure: float = Field(ge=0.0, le=1.0)
    frame_pressure: float = Field(ge=0.0, le=1.0)
    device_pressure: float = Field(ge=0.0, le=1.0)
    noise_pressure: float = Field(ge=0.0, le=1.0)
    total_pressure: float = Field(ge=0.0, le=1.0)


class StressProbePoint(RuntimeTelemetry):
    tapping_variance_ms: float = Field(default=0.0, ge=0.0)
    stage: Literal["baseline", "stress"] = "baseline"


class StressCalibrationIn(BaseModel):
    probe_points: list[StressProbePoint] = Field(min_length=6, max_length=240)


class StressCalibrationOut(BaseModel):
    hit_slope: float = Field(default=0.0)
    hit_intercept: float = Field(default=0.0)
    hit_r2: float = Field(default=0.0, ge=0.0, le=1.0)
    calibration_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    baseline_load_index: float = Field(default=0.0, ge=0.0, le=1.0)
    peak_load_index: float = Field(default=0.0, ge=0.0, le=1.0)
    sample_count: int = Field(default=0, ge=0)


class StressCalibrationApplyIn(BaseModel):
    features: CalibrationFeatureSet
    telemetry: RuntimeTelemetry
    hit_slope: float = Field(default=0.0)
    hit_intercept: float = Field(default=0.0)
    hit_r2: float = Field(default=0.0, ge=0.0, le=1.0)
    calibration_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)


class StressCalibrationApplyOut(BaseModel):
    corrected_features: CalibrationFeatureSet
    confound_vector: ConfoundVector
    current_load_index: float = Field(ge=0.0, le=1.0)
    predicted_hit_variance_ms: float = Field(ge=0.0)
    reliability_score: float = Field(ge=0.0, le=1.0)
    residual_bias_index: float = Field(ge=0.0, le=1.0)
    low_confidence_reason_codes: list[str] = Field(default_factory=list)


class CalibrationEstimateIn(CalibrationFeatureSet, RuntimeTelemetry):
    pass


class CalibrationApplyIn(BaseModel):
    features: CalibrationFeatureSet
    confound_vector: ConfoundVector


class CalibrationOut(BaseModel):
    corrected_features: CalibrationFeatureSet
    confound_vector: ConfoundVector
    reliability_score: float = Field(ge=0.0, le=1.0)
    residual_bias_index: float = Field(ge=0.0, le=1.0)
    low_confidence_reason_codes: list[str] = Field(default_factory=list)


class FusionInferenceOut(BaseModel):
    fused_probabilities: dict[LabelType, float]
    predicted_class: LabelType
    risk_score: float
    conformal_confidence: float
    hdi_95: tuple[float, float]
    used_modalities: list[str]


class FusionInferenceV2In(FusionInferenceIn, RuntimeTelemetry):
    pass


class FusionInferenceV2Out(BaseModel):
    raw_fused_probabilities: dict[LabelType, float]
    fused_probabilities: dict[LabelType, float]
    predicted_class: LabelType
    raw_risk_score: float
    corrected_risk_score: float
    reliability_score: float = Field(ge=0.0, le=1.0)
    residual_bias_index: float = Field(ge=0.0, le=1.0)
    low_confidence_reason_codes: list[str] = Field(default_factory=list)
    conformal_confidence: float
    hdi_95: tuple[float, float]
    used_modalities: list[str]
    confound_vector: ConfoundVector


class FusionInferenceV3In(FusionInferenceV2In):
    hit_slope: float = Field(default=0.0)
    hit_intercept: float = Field(default=0.0)
    hit_r2: float = Field(default=0.0, ge=0.0, le=1.0)
    calibration_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)


class FusionInferenceV3Out(FusionInferenceV2Out):
    hit_slope: float = Field(default=0.0)
    hit_intercept: float = Field(default=0.0)
    hit_r2: float = Field(default=0.0, ge=0.0, le=1.0)
    calibration_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    invariance_delta: float = Field(ge=0.0, le=1.0)
    decision_state: DecisionStateType
    decision_reason_codes: list[str] = Field(default_factory=list)


class DiagnosticsOut(BaseModel):
    user_id: str
    sample_count: int
    ks_p_value: float
    hotelling_p_value: float
    baseline_count: int
    recent_count: int


class AdaptationUpdateIn(BaseModel):
    user_id: str = Field(min_length=8, max_length=64)
    corrected_risk_score: float = Field(ge=0.0, le=1.0)
    reliability_score: float = Field(ge=0.0, le=1.0)
    invariance_delta: float = Field(ge=0.0, le=1.0)
    calibration_quality_score: float = Field(ge=0.0, le=1.0)
    decision_state: DecisionStateType
    low_confidence_reason_codes: list[str] = Field(default_factory=list)


class AdaptationUpdateOut(BaseModel):
    adaptation_applied: bool
    rollback_triggered: bool
    profile_version: int = Field(ge=1)
    rollback_count: int = Field(ge=0)
    previous_baseline_risk: float = Field(ge=0.0, le=1.0)
    adapted_baseline_risk: float = Field(ge=0.0, le=1.0)
    bounded_update_delta: float
    adaptation_radius: float = Field(ge=0.0, le=0.2)
    safety_state: Literal["LOCKED", "GUARDED", "ADAPTED"]
    reason_codes: list[str] = Field(default_factory=list)
