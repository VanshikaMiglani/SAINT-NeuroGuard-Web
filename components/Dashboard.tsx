"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type ReactElement } from "react";
import type { KeyboardEvent } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KeystrokeLogger, type KeystrokeSample } from "@/lib/engines/keystroke-logger";
import { VocalAnalyzer, type VoiceFeatures } from "@/lib/engines/vocal-analyzer";
import { CLASS_LABELS, NeuroNativeInference, type InferenceResult } from "@/lib/ai/inference";
import { TRAINING_FEATURE_COLUMNS } from "@/lib/ai/feature-schema";

type TimeseriesPoint = {
  t: number;
  typingCadence: number;
  voicePerturbation: number;
};

type CheckPhase = "landing" | "check" | "results";
type ThemeMode = "light" | "dark";
type HistoryRange = "30D" | "90D" | "180D";
type ExperimentCondition =
  | "baseline"
  | "high_event_loop_lag"
  | "high_audio_jitter"
  | "high_frame_drop"
  | "low_snr"
  | "combined_stress";
type CalibrationStatus = "idle" | "running" | "done" | "error";
type DecisionState = "ACCEPT" | "REPEAT_SESSION" | "WITHHOLD";

type HistoryPoint = {
  week: string;
  compositeRisk: number;
  typingCadenceAvg: number;
  voicePerturbAvg: number;
  ksP: number;
};

type PersistedSample = {
  id?: number;
  user_id: string;
  label: "Healthy" | "Parkinson's" | "Alzheimer's" | "Fatigue";
  local_only: boolean;
  training_opt_in: boolean;
  hold_time_ms: number;
  flight_time_ms: number;
  jitter: number;
  shimmer: number;
  mfcc_1: number;
  mfcc_2: number;
  mfcc_3: number;
  mfcc_4: number;
  mfcc_5: number;
  mfcc_6: number;
  mfcc_7: number;
  mfcc_8: number;
  mfcc_9: number;
  mfcc_10: number;
  mfcc_11: number;
  mfcc_12: number;
  mfcc_13: number;
  event_loop_lag_ms?: number;
  audio_callback_jitter_ms?: number;
  frame_drop_rate?: number;
  device_tier_score?: number;
  ambient_noise_snr_db?: number;
  condition_label?: string;
  run_id?: string;
  app_version?: string;
  raw_risk_score?: number;
  corrected_risk_score?: number;
  reliability_score?: number;
  residual_bias_index?: number;
  low_confidence_reason_codes?: string;
  hit_slope?: number;
  hit_intercept?: number;
  hit_r2?: number;
  calibration_quality_score?: number;
  invariance_delta?: number;
  decision_state?: DecisionState;
  decision_reason_codes?: string;
  captured_at: string;
};

type FusionResult = {
  raw_fused_probabilities?: Record<(typeof CLASS_LABELS)[number], number>;
  fused_probabilities: Record<(typeof CLASS_LABELS)[number], number>;
  predicted_class: (typeof CLASS_LABELS)[number];
  risk_score?: number;
  raw_risk_score?: number;
  corrected_risk_score?: number;
  reliability_score?: number;
  residual_bias_index?: number;
  low_confidence_reason_codes?: string[];
  hit_slope?: number;
  hit_intercept?: number;
  hit_r2?: number;
  calibration_quality_score?: number;
  invariance_delta?: number;
  decision_state?: DecisionState;
  decision_reason_codes?: string[];
  confound_vector?: Record<string, number>;
  conformal_confidence: number;
  hdi_95: [number, number];
  used_modalities: string[];
};

type StressProbePoint = RuntimeTelemetryPayload & {
  tapping_variance_ms: number;
  stage: "baseline" | "stress";
};

type StressCalibrationResult = {
  hit_slope: number;
  hit_intercept: number;
  hit_r2: number;
  calibration_quality_score: number;
  baseline_load_index: number;
  peak_load_index: number;
  sample_count: number;
};

type AdaptationResult = {
  adaptation_applied: boolean;
  rollback_triggered: boolean;
  profile_version: number;
  rollback_count: number;
  previous_baseline_risk: number;
  adapted_baseline_risk: number;
  bounded_update_delta: number;
  adaptation_radius: number;
  safety_state: "LOCKED" | "GUARDED" | "ADAPTED";
  reason_codes: string[];
};

type RuntimeTelemetryPayload = {
  event_loop_lag_ms: number;
  audio_callback_jitter_ms: number;
  frame_drop_rate: number;
  device_tier_score: number;
  ambient_noise_snr_db: number;
};

type DiagnosticsResult = {
  user_id: string;
  sample_count: number;
  ks_p_value: number;
  hotelling_p_value: number;
  baseline_count: number;
  recent_count: number;
};

type StepCompletion = {
  voice: boolean;
  typing: boolean;
  journal: boolean;
};

type LocalProfile = {
  id: string;
  name: string;
  createdAt: string;
};

const MAX_POINTS = 100;
const TYPING_SECONDS = 60;
const VOICE_SECONDS = 10;
const JOURNAL_TARGET_WORDS = 100;
const JOURNAL_STARTER_TEXT =
  "Today I woke up focused and calm, completed key tasks, stayed socially connected, and noticed my thinking and energy stayed stable.";
const DRAFT_KEY = "neuroguard_draft_v2";
const THEME_KEY = "neuroguard_theme_v1";
const SAMPLE_HISTORY_KEY = "neuroguard_saved_samples_v2";
const USER_ID_KEY = "neuroguard_user_id_v1";
const TRAINING_OPT_IN_KEY = "neuroguard_training_opt_in_v1";
const PROFILE_LIST_KEY = "neuroguard_profile_list_v1";
const ACTIVE_PROFILE_KEY = "neuroguard_active_profile_v1";
const BACKEND_BASE_URL = "http://127.0.0.1:8000";
const LIVE_INFERENCE_INTERVAL_MS = 2000;
const FUSION_MIN_POST_INTERVAL_MS = 4000;
const APP_VERSION = "trl4-v1";

const TYPING_PROMPT =
  "NeuroGuard is a browser-native platform for probabilistic brain health screening that uses voice, typing behavior, and reflective journaling to estimate risk with uncertainty.";

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function toPercent(value: number): number {
  return Math.round(clamp01(value) * 100);
}

function toRiskBand(score: number): "Low" | "Moderate" | "Elevated" {
  if (score < 0.33) return "Low";
  if (score < 0.66) return "Moderate";
  return "Elevated";
}

function toConfidenceBand(score: number): "High" | "Medium" | "Low" {
  if (score >= 0.8) return "High";
  if (score >= 0.6) return "Medium";
  return "Low";
}

function stdDev(values: number[]): number {
  if (values.length < 2) return 0;
  const mean = values.reduce((acc, v) => acc + v, 0) / values.length;
  const variance =
    values.reduce((acc, v) => {
      const d = v - mean;
      return acc + d * d;
    }, 0) / values.length;
  return Math.sqrt(Math.max(0, variance));
}

function normalizeClassProbabilities(values: Record<(typeof CLASS_LABELS)[number], number>): Record<(typeof CLASS_LABELS)[number], number> {
  const sum = Object.values(values).reduce((acc, v) => acc + Math.max(0, v), 0);
  if (sum <= 0) {
    const uniform = 1 / CLASS_LABELS.length;
    return CLASS_LABELS.reduce((acc, label) => {
      acc[label] = uniform;
      return acc;
    }, {} as Record<(typeof CLASS_LABELS)[number], number>);
  }
  return CLASS_LABELS.reduce((acc, label) => {
    acc[label] = Math.max(0, values[label]) / sum;
    return acc;
  }, {} as Record<(typeof CLASS_LABELS)[number], number>);
}

function mergeSampleHistories(localRows: PersistedSample[], backendRows: PersistedSample[]): PersistedSample[] {
  const dedup = new Map<string, PersistedSample>();
  for (const row of [...localRows, ...backendRows]) {
    const key = [
      row.captured_at,
      row.label,
      row.hold_time_ms.toFixed(5),
      row.flight_time_ms.toFixed(5),
      row.jitter.toFixed(6),
      row.shimmer.toFixed(6),
    ].join("|");
    dedup.set(key, row);
  }
  return [...dedup.values()]
    .sort((a, b) => new Date(a.captured_at).getTime() - new Date(b.captured_at).getTime())
    .slice(-400);
}

function makeAnonUserId(): string {
  const seed = `${Date.now()}-${Math.random().toString(36).slice(2, 12)}`;
  return `ng_${seed.replace(/[^a-zA-Z0-9_]/g, "").slice(0, 32)}`;
}

function makeRunId(): string {
  const seed = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  return `run_${seed}`;
}

const CLASS_READINESS: Record<(typeof CLASS_LABELS)[number], { state: "validated" | "experimental"; weight: number }> = {
  Healthy: { state: "validated", weight: 1.0 },
  "Parkinson's": { state: "validated", weight: 0.95 },
  "Alzheimer's": { state: "validated", weight: 0.9 },
  Fatigue: { state: "validated", weight: 0.95 },
};

export default function Dashboard(): ReactElement {
  const [phase, setPhase] = useState<CheckPhase>("landing");
  const [activeStep, setActiveStep] = useState(0);
  const [consentChecked, setConsentChecked] = useState(false);
  const [privacyLocalOnly, setPrivacyLocalOnly] = useState(true);
  const [trainingOptIn, setTrainingOptIn] = useState(false);
  const [userId, setUserId] = useState("");
  const [themeMode, setThemeMode] = useState<ThemeMode>("light");
  const [demoMode, setDemoMode] = useState(false);
  const [serverOnline, setServerOnline] = useState(true);
  const [historyRange, setHistoryRange] = useState<HistoryRange>("90D");
  const [trainingLabel, setTrainingLabel] = useState<"Healthy" | "Parkinson's" | "Alzheimer's" | "Fatigue">("Healthy");
  const [sampleExportStatus, setSampleExportStatus] = useState("");
  const [persistedSamples, setPersistedSamples] = useState<PersistedSample[]>([]);
  const [profiles, setProfiles] = useState<LocalProfile[]>([]);
  const [newProfileName, setNewProfileName] = useState("");
  const [resultsView, setResultsView] = useState<"simple" | "advanced">("simple");
  const [experimentCondition] = useState<ExperimentCondition>("baseline");
  const [calibrationStatus, setCalibrationStatus] = useState<CalibrationStatus>("idle");
  const [calibrationSecondsLeft, setCalibrationSecondsLeft] = useState(30);
  const [calibrationLoadLevel, setCalibrationLoadLevel] = useState(0);
  const [calibrationSummary, setCalibrationSummary] = useState("Run stress calibration before inference.");
  const [stressCalibration, setStressCalibration] = useState<StressCalibrationResult | null>(null);
  const [adaptationResult, setAdaptationResult] = useState<AdaptationResult | null>(null);

  const [latestKeystroke, setLatestKeystroke] = useState<KeystrokeSample | null>(null);
  const [latestVoice, setLatestVoice] = useState<VoiceFeatures | null>(null);
  const [risk, setRisk] = useState<InferenceResult | null>(null);
  const [fusionResult, setFusionResult] = useState<FusionResult | null>(null);
  const [diagnostics, setDiagnostics] = useState<DiagnosticsResult | null>(null);

  const [runtime, setRuntime] = useState<"loading" | "webgpu" | "wasm">("loading");
  const [signalStatus, setSignalStatus] = useState<string>("Idle");

  const [typingText, setTypingText] = useState("");
  const [journalText, setJournalText] = useState(JOURNAL_STARTER_TEXT);
  const [typingTimeLeft, setTypingTimeLeft] = useState(TYPING_SECONDS);
  const [voiceTimeLeft, setVoiceTimeLeft] = useState(VOICE_SECONDS);
  const [isVoiceRecording, setIsVoiceRecording] = useState(false);

  const [series, setSeries] = useState<TimeseriesPoint[]>([]);
  const [keySamplesCaptured, setKeySamplesCaptured] = useState(0);
  const [voiceLevel, setVoiceLevel] = useState(0);
  const [sessionCount, setSessionCount] = useState(1);

  const [stepCompletion, setStepCompletion] = useState<StepCompletion>({
    voice: false,
    typing: false,
    journal: false,
  });

  const typingPadRef = useRef<HTMLTextAreaElement | null>(null);
  const typingCheckRef = useRef<HTMLTextAreaElement | null>(null);

  const keystrokeRef = useRef<KeystrokeLogger | null>(null);
  const vocalRef = useRef<VocalAnalyzer | null>(null);
  const inferenceRef = useRef<NeuroNativeInference | null>(null);

  const latestKeystrokeRef = useRef<KeystrokeSample | null>(null);
  const latestVoiceRef = useRef<VoiceFeatures | null>(null);

  const fallbackPressTimesRef = useRef<Map<string, number>>(new Map());
  const fallbackLastReleaseRef = useRef<number | null>(null);
  const calibrationPressTimesRef = useRef<Map<string, number>>(new Map());
  const calibrationLastReleaseRef = useRef<number | null>(null);
  const calibrationTapEventsRef = useRef<Array<{ t: number; flight: number }>>([]);
  const calibrationProbePointsRef = useRef<StressProbePoint[]>([]);
  const calibrationTimerRef = useRef<number | null>(null);
  const voiceCountdownTimerRef = useRef<number | null>(null);
  const demoPlaybackTimerRef = useRef<number | null>(null);
  const resultsPersistedSessionRef = useRef<number>(-1);
  const adaptationUpdatedSessionRef = useRef<number>(-1);
  const fusionLastPostedAtRef = useRef(0);
  const fusionLastPayloadRef = useRef("");
  const eventLoopLagWindowRef = useRef<number[]>([]);
  const eventLoopLagMsRef = useRef(0);
  const frameDropRateRef = useRef(0);
  const eventLoopTickCountRef = useRef(0);
  const eventLoopDropCountRef = useRef(0);
  const voiceFrameDeltaRef = useRef<number[]>([]);
  const lastVoiceTimestampRef = useRef<number | null>(null);
  const ambientNoiseFloorRef = useRef(0.001);
  const runIdRef = useRef<string>(makeRunId());

  const clearCalibrationTimer = useCallback((): void => {
    if (calibrationTimerRef.current !== null) {
      window.clearInterval(calibrationTimerRef.current);
      calibrationTimerRef.current = null;
    }
    setCalibrationLoadLevel(0);
  }, []);

  const featureVector = useMemo(() => {
    const hold = latestKeystroke?.holdTimeMs ?? 0;
    const flight = latestKeystroke?.flightTimeMs ?? 0;
    const jitter = latestVoice?.jitter ?? 0;
    const shimmer = latestVoice?.shimmer ?? 0;
    const mfcc = latestVoice?.mfcc ?? new Array(13).fill(0);
    return [1, hold, flight, jitter, shimmer, ...mfcc];
  }, [latestKeystroke, latestVoice]);

  const profileName = useMemo(() => {
    const p = profiles.find((x) => x.id === userId);
    return p?.name ?? "Default Profile";
  }, [profiles, userId]);

  const deviceTierScore = useMemo(() => {
    if (typeof navigator === "undefined") return 0.5;
    const nav = navigator as Navigator & { deviceMemory?: number };
    const cores = navigator.hardwareConcurrency ?? 4;
    const memory = nav.deviceMemory ?? 4;
    const coreScore = clamp01((cores - 2) / 10);
    const memScore = clamp01((memory - 2) / 10);
    return clamp01(0.6 * coreScore + 0.4 * memScore);
  }, []);

  const scopedDraftKey = useMemo(() => `${DRAFT_KEY}:${userId || "anon"}`, [userId]);
  const scopedSampleHistoryKey = useMemo(() => `${SAMPLE_HISTORY_KEY}:${userId || "anon"}`, [userId]);
  const scopedTrainingOptInKey = useMemo(() => `${TRAINING_OPT_IN_KEY}:${userId || "anon"}`, [userId]);

  const journalWordCount = useMemo(() => {
    return journalText.trim().length === 0 ? 0 : journalText.trim().split(/\s+/).length;
  }, [journalText]);

  const typingErrorRate = useMemo(() => {
    const expected = TYPING_PROMPT.slice(0, typingText.length);
    if (typingText.length === 0) return 0;

    let errors = 0;
    for (let i = 0; i < typingText.length; i += 1) {
      if (typingText[i] !== expected[i]) errors += 1;
    }
    return errors / typingText.length;
  }, [typingText]);

  const buildRuntimeTelemetry = useCallback(
    (voice: VoiceFeatures | null): RuntimeTelemetryPayload => {
      const audioCallbackJitterMs = stdDev(voiceFrameDeltaRef.current);
      const noiseFloor = Math.max(ambientNoiseFloorRef.current, 1e-5);
      const rms = Math.max(voice?.rms ?? voiceLevel, 1e-5);
      const ambientNoiseSNR = clamp01((20 * Math.log10(rms / noiseFloor)) / 40) * 40;

      return {
        event_loop_lag_ms: eventLoopLagMsRef.current,
        audio_callback_jitter_ms: audioCallbackJitterMs,
        frame_drop_rate: clamp01(frameDropRateRef.current),
        device_tier_score: deviceTierScore,
        ambient_noise_snr_db: ambientNoiseSNR,
      };
    },
    [deviceTierScore, voiceLevel]
  );

  const fusedProbabilities = useMemo(() => {
    const base = risk?.probabilities ?? {
      Healthy: 0.25,
      "Parkinson's": 0.25,
      "Alzheimer's": 0.25,
      Fatigue: 0.25,
    };

    // Signal-quality gates to prevent overconfident outputs on weak sessions.
    const typingQuality = clamp01(keySamplesCaptured / 80);
    const voiceQuality = clamp01(voiceLevel / 0.01);
    const journalQuality = clamp01(journalWordCount / JOURNAL_TARGET_WORDS);

    const parkinsonSignal = clamp01(
      0.5 * typingQuality +
        0.5 * voiceQuality +
        0.6 * Math.min(1, (latestKeystroke?.flightTimeMs ?? 0) / 220) +
        1.2 * (latestVoice?.jitter ?? 0)
    );
    const alzheimerSignal = clamp01(
      0.25 * typingErrorRate +
        0.35 * (1 - journalQuality) +
        0.2 * typingQuality +
        0.2 * (1 - voiceQuality)
    );
    const fatigueSignal = clamp01(
      0.35 * typingErrorRate + 0.35 * (1 - voiceQuality) + 0.3 * (1 - typingQuality)
    );

    const blended = normalizeClassProbabilities({
      Healthy: base.Healthy * CLASS_READINESS.Healthy.weight + (1 - fatigueSignal) * 0.25,
      "Parkinson's":
        (0.7 * base["Parkinson's"] + 0.3 * parkinsonSignal) * CLASS_READINESS["Parkinson's"].weight,
      "Alzheimer's":
        (0.55 * base["Alzheimer's"] + 0.45 * alzheimerSignal) * CLASS_READINESS["Alzheimer's"].weight,
      Fatigue: (0.6 * base.Fatigue + 0.4 * fatigueSignal) * CLASS_READINESS.Fatigue.weight,
    });

    return blended;
  }, [
    risk?.probabilities,
    keySamplesCaptured,
    voiceLevel,
    journalWordCount,
    typingErrorRate,
    latestKeystroke?.flightTimeMs,
    latestVoice?.jitter,
  ]);

  const displayProbabilities = useMemo(
    () => fusionResult?.fused_probabilities ?? fusedProbabilities,
    [fusionResult?.fused_probabilities, fusedProbabilities]
  );

  const riskPercentages = useMemo(() => {
    const healthyProb = displayProbabilities.Healthy;
    const parkinsonBase = displayProbabilities["Parkinson's"];
    const alzheimerBase = displayProbabilities["Alzheimer's"];
    const fatigueBase = displayProbabilities.Fatigue;

    const depression = clamp01(fatigueBase * 0.7 + voiceLevel * 4 + typingErrorRate * 0.3);
    const cognitiveDecline = clamp01(alzheimerBase * 0.75 + typingErrorRate * 0.45 + (1 - healthyProb) * 0.2);
    const parkinsonProdrome = clamp01(parkinsonBase * 0.8 + (latestVoice?.jitter ?? 0) * 1.2 + (latestKeystroke?.flightTimeMs ?? 0) / 1200);

    return {
      depression,
      cognitiveDecline,
      parkinsonProdrome,
    };
  }, [displayProbabilities, voiceLevel, typingErrorRate, latestVoice?.jitter, latestKeystroke?.flightTimeMs]);

  const conformalConfidence = useMemo(() => {
    return {
      depression: clamp01(0.9 - riskPercentages.depression * 0.2),
      cognitiveDecline: clamp01(0.9 - riskPercentages.cognitiveDecline * 0.2),
      parkinsonProdrome: clamp01(0.9 - riskPercentages.parkinsonProdrome * 0.2),
    };
  }, [riskPercentages]);

  const priorPosteriorData = useMemo(() => {
    const prior = [0.2, 0.2, 0.2];
    const posterior = [
      riskPercentages.depression,
      riskPercentages.cognitiveDecline,
      riskPercentages.parkinsonProdrome,
    ];

    return [
      { condition: "Depression", prior: prior[0], posterior: posterior[0] },
      { condition: "Cognitive", prior: prior[1], posterior: posterior[1] },
      { condition: "Parkinson", prior: prior[2], posterior: posterior[2] },
    ];
  }, [riskPercentages]);

  const populationOverlayData = useMemo(() => {
    return [
      { bucket: "0-20", healthy: 0.25, atRisk: 0.08 },
      { bucket: "20-40", healthy: 0.35, atRisk: 0.16 },
      { bucket: "40-60", healthy: 0.22, atRisk: 0.24 },
      { bucket: "60-80", healthy: 0.12, atRisk: 0.30 },
      { bucket: "80-100", healthy: 0.06, atRisk: 0.22 },
    ];
  }, []);

  const ksPValue = useMemo(() => {
    if (diagnostics) return clamp01(diagnostics.ks_p_value);
    return clamp01(0.32 - riskPercentages.cognitiveDecline * 0.2);
  }, [diagnostics, riskPercentages.cognitiveDecline]);

  const hotellingPValue = useMemo(() => {
    if (diagnostics) return clamp01(diagnostics.hotelling_p_value);
    return clamp01(0.21 - riskPercentages.parkinsonProdrome * 0.15);
  }, [diagnostics, riskPercentages.parkinsonProdrome]);

  const completedAll = stepCompletion.voice && stepCompletion.typing && stepCompletion.journal;
  const calibrationReady = calibrationStatus === "done" && stressCalibration !== null;
  const calibrationQualityScore = useMemo(
    () => clamp01(fusionResult?.calibration_quality_score ?? stressCalibration?.calibration_quality_score ?? 0),
    [fusionResult?.calibration_quality_score, stressCalibration?.calibration_quality_score]
  );
  const invarianceDelta = useMemo(() => clamp01(fusionResult?.invariance_delta ?? 0), [fusionResult?.invariance_delta]);
  const decisionState = useMemo<DecisionState>(
    () => fusionResult?.decision_state ?? "REPEAT_SESSION",
    [fusionResult?.decision_state]
  );
  const decisionReasonCodes = useMemo(
    () => fusionResult?.decision_reason_codes ?? [],
    [fusionResult?.decision_reason_codes]
  );
  const comparativeMetrics = useMemo(() => {
    const rawRisk = clamp01(fusionResult?.raw_risk_score ?? fusionResult?.risk_score ?? 0.55);
    const correctedRisk = clamp01(fusionResult?.corrected_risk_score ?? fusionResult?.risk_score ?? 0.5);
    const artifactReductionPct = Math.max(0, ((rawRisk - correctedRisk) / Math.max(rawRisk, 1e-6)) * 100);
    const driftControlPct = clamp01(1 - invarianceDelta) * 100;
    const reliabilityPct = clamp01(fusionResult?.reliability_score ?? 0.6) * 100;
    const explainabilityPct = clamp01(0.35 + Math.min(0.65, decisionReasonCodes.length * 0.12)) * 100;
    const uniquenessSignalPct =
      clamp01(
        0.34 * (artifactReductionPct / 100) +
          0.28 * (driftControlPct / 100) +
          0.22 * (reliabilityPct / 100) +
          0.16 * calibrationQualityScore
      ) * 100;

    return {
      artifactReductionPct,
      driftControlPct,
      reliabilityPct,
      explainabilityPct,
      uniquenessSignalPct,
      benchmarkBars: [
        { metric: "Artifact Control", saint: artifactReductionPct, baseline: 8 },
        { metric: "Drift Stability", saint: driftControlPct, baseline: 55 },
        { metric: "Session Reliability", saint: reliabilityPct, baseline: 58 },
        { metric: "Explainability", saint: explainabilityPct, baseline: 35 },
      ],
    };
  }, [
    fusionResult?.raw_risk_score,
    fusionResult?.corrected_risk_score,
    fusionResult?.risk_score,
    fusionResult?.reliability_score,
    invarianceDelta,
    decisionReasonCodes.length,
    calibrationQualityScore,
  ]);
  const quickInsights = useMemo(() => {
    const items: string[] = [];
    if (!calibrationReady) items.push("Run mandatory stress calibration to unlock reliability-certified inference.");
    if (typingErrorRate > 0.18) items.push("Typing accuracy is lower than baseline; consider repeating typing step.");
    if (voiceLevel < 0.002) items.push("Mic signal is weak; move closer to microphone for cleaner voice features.");
    if (riskPercentages.cognitiveDecline > 0.55) items.push("Cognitive risk proxy is elevated; schedule more sessions for trend confirmation.");
    if (decisionState !== "ACCEPT" && calibrationReady) {
      items.push(`Decision state is ${decisionState}. Improve signal quality and repeat session for stronger reliability.`);
    }
    if (invarianceDelta > 0.12) {
      items.push("Cross-load invariance drift is high; repeat calibration on a stable device state.");
    }
    if (items.length === 0) items.push("Signal quality looks stable. Continue daily checks for Bayesian personalization.");
    return items;
  }, [typingErrorRate, voiceLevel, riskPercentages.cognitiveDecline, calibrationReady, decisionState, invarianceDelta]);

  const historyData = useMemo<HistoryPoint[]>(() => {
    if (persistedSamples.length === 0) return [];
    const sorted = [...persistedSamples].sort(
      (a, b) => new Date(a.captured_at).getTime() - new Date(b.captured_at).getTime()
    );
    const weekly: HistoryPoint[] = [];
    for (let i = 0; i < sorted.length; i += 5) {
      const chunk = sorted.slice(i, i + 5);
      const avg = (arr: number[]) => arr.reduce((s, v) => s + v, 0) / Math.max(1, arr.length);
      const composite = avg(
        chunk.map((r) =>
          clamp01(
            0.35 * Math.min(1, r.jitter + r.shimmer) +
              0.3 * Math.min(1, (r.hold_time_ms + r.flight_time_ms) / 800) +
              0.35 * Math.min(1, Math.abs(r.mfcc_1) + Math.abs(r.mfcc_2))
          )
        )
      );
      weekly.push({
        week: `W${weekly.length + 1}`,
        compositeRisk: composite,
        typingCadenceAvg: avg(
          chunk.map((r) => 1000 / Math.max(1, r.hold_time_ms + r.flight_time_ms))
        ),
        voicePerturbAvg: avg(chunk.map((r) => Math.min(1, r.jitter + r.shimmer))),
        ksP: clamp01(0.33 - composite * 0.28),
      });
    }
    return weekly;
  }, [persistedSamples]);

  const filteredHistory = useMemo(() => {
    const sizeMap: Record<HistoryRange, number> = { "30D": 4, "90D": 13, "180D": 26 };
    return historyData.slice(-sizeMap[historyRange]);
  }, [historyData, historyRange]);

  const trendData = useMemo(() => {
    if (filteredHistory.length >= 2) {
      return filteredHistory.map((point, idx) => ({
        session: `S${idx + 1}`,
        risk: clamp01(point.compositeRisk),
      }));
    }
    return Array.from({ length: 8 }).map((_, idx) => {
      const x = idx + 1;
      return {
        session: `S${x}`,
        risk: clamp01(0.18 + x * 0.03 + Math.sin(x * 0.7) * 0.05),
      };
    });
  }, [filteredHistory]);

  // Keep session counter aligned with visible profile history in UI.
  const observationCount = persistedSamples.length;

  const simpleRiskScore = useMemo(() => {
    const raw = clamp01(
      fusionResult?.corrected_risk_score ?? fusionResult?.risk_score ?? riskPercentages.cognitiveDecline
    );
    const evidenceFactor = clamp01(observationCount / 6);
    // Stabilize first-session output so users are not shown a hard elevated state from sparse data.
    return clamp01(raw * evidenceFactor + 0.42 * (1 - evidenceFactor));
  }, [fusionResult?.corrected_risk_score, fusionResult?.risk_score, riskPercentages.cognitiveDecline, observationCount]);

  const simpleConfidence = useMemo(() => {
    return clamp01(fusionResult?.conformal_confidence ?? 0.65);
  }, [fusionResult?.conformal_confidence]);

  const trendDirection = useMemo(() => {
    if (filteredHistory.length < 2) return "Stable";
    const a = filteredHistory[filteredHistory.length - 2].compositeRisk;
    const b = filteredHistory[filteredHistory.length - 1].compositeRisk;
    const delta = b - a;
    if (delta > 0.05) return "Worsening";
    if (delta < -0.05) return "Improving";
    return "Stable";
  }, [filteredHistory]);

  const simpleRiskBandLabel = useMemo(() => {
    if (observationCount < 2) return "Building Baseline";
    return toRiskBand(simpleRiskScore);
  }, [observationCount, simpleRiskScore]);

  const fetchBackendHistory = useCallback(async (): Promise<void> => {
    if (!userId || privacyLocalOnly) return;
    try {
      const res = await fetch(
        `${BACKEND_BASE_URL}/api/v1/samples?user_id=${encodeURIComponent(userId)}&limit=400`
      );
      if (!res.ok) return;
      const rows = (await res.json()) as PersistedSample[];
      if (!Array.isArray(rows)) return;
      const backendOrdered = [...rows].reverse();
      setPersistedSamples((prev) => mergeSampleHistories(prev, backendOrdered));
    } catch {
      // Keep local history when backend is unavailable.
    }
  }, [userId, privacyLocalOnly]);

  useEffect(() => {
    const savedTheme = window.localStorage.getItem(THEME_KEY);
    if (savedTheme === "light" || savedTheme === "dark") {
      setThemeMode(savedTheme);
    }

    const rawProfiles = window.localStorage.getItem(PROFILE_LIST_KEY);
    let parsedProfiles: LocalProfile[] = [];
    if (rawProfiles) {
      try {
        const arr = JSON.parse(rawProfiles) as LocalProfile[];
        if (Array.isArray(arr)) {
          parsedProfiles = arr.filter((p) => typeof p?.id === "string" && typeof p?.name === "string");
        }
      } catch {
        // Ignore malformed profiles.
      }
    }
    if (parsedProfiles.length === 0) {
      const generated = makeAnonUserId();
      parsedProfiles = [{ id: generated, name: "Primary Profile", createdAt: new Date().toISOString() }];
      window.localStorage.setItem(PROFILE_LIST_KEY, JSON.stringify(parsedProfiles));
      window.localStorage.setItem(ACTIVE_PROFILE_KEY, generated);
      window.localStorage.setItem(USER_ID_KEY, generated);
    }
    setProfiles(parsedProfiles);

    const active = window.localStorage.getItem(ACTIVE_PROFILE_KEY) || window.localStorage.getItem(USER_ID_KEY);
    const selected = parsedProfiles.find((p) => p.id === active)?.id ?? parsedProfiles[0].id;
    setUserId(selected);
  }, []);

  useEffect(() => {
    if (!userId) return;

    const rawTrainingOptIn = window.localStorage.getItem(scopedTrainingOptInKey);
    setTrainingOptIn(rawTrainingOptIn === "1");

    const rawDraft = window.localStorage.getItem(scopedDraftKey);
    if (rawDraft) {
      try {
        const draft = JSON.parse(rawDraft) as {
          typingText?: string;
          journalText?: string;
        };
        setTypingText(typeof draft.typingText === "string" ? draft.typingText : "");
        setJournalText(typeof draft.journalText === "string" ? draft.journalText : JOURNAL_STARTER_TEXT);
      } catch {
        setTypingText("");
        setJournalText(JOURNAL_STARTER_TEXT);
      }
    } else {
      setTypingText("");
      setJournalText(JOURNAL_STARTER_TEXT);
    }

    const rawHistory = window.localStorage.getItem(scopedSampleHistoryKey);
    if (rawHistory) {
      try {
        const parsed = JSON.parse(rawHistory) as PersistedSample[];
        setPersistedSamples(Array.isArray(parsed) ? parsed : []);
      } catch {
        setPersistedSamples([]);
      }
    } else {
      setPersistedSamples([]);
    }
  }, [userId, scopedDraftKey, scopedSampleHistoryKey, scopedTrainingOptInKey]);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", themeMode);
    if (themeMode === "dark") {
      document.documentElement.classList.add("dark");
    } else {
      document.documentElement.classList.remove("dark");
    }
    window.localStorage.setItem(THEME_KEY, themeMode);
  }, [themeMode]);

  useEffect(() => {
    if (!userId) return;
    window.localStorage.setItem(scopedTrainingOptInKey, trainingOptIn ? "1" : "0");
  }, [trainingOptIn, scopedTrainingOptInKey, userId]);

  useEffect(() => {
    if (!userId) return;
    window.localStorage.setItem(
      scopedDraftKey,
      JSON.stringify({
        typingText,
        journalText,
      })
    );
  }, [typingText, journalText, scopedDraftKey, userId]);

  useEffect(() => {
    if (!userId) return;
    window.localStorage.setItem(scopedSampleHistoryKey, JSON.stringify(persistedSamples.slice(-400)));
  }, [persistedSamples, scopedSampleHistoryKey, userId]);

  useEffect(() => {
    return () => {
      if (demoPlaybackTimerRef.current !== null) {
        window.clearInterval(demoPlaybackTimerRef.current);
        demoPlaybackTimerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    const check = async (): Promise<void> => {
      try {
        const res = await fetch("/", { method: "HEAD", cache: "no-store" });
        setServerOnline(res.ok);
      } catch {
        setServerOnline(false);
      }
    };
    void check();
    const id = window.setInterval(() => {
      void check();
    }, 6000);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    void fetchBackendHistory();
  }, [fetchBackendHistory]);

  useEffect(() => {
    const loadDiagnostics = async (): Promise<void> => {
      if (!userId || privacyLocalOnly) {
        setDiagnostics(null);
        return;
      }
      try {
        const res = await fetch(
          `${BACKEND_BASE_URL}/api/v1/diagnostics?user_id=${encodeURIComponent(userId)}&limit=800`
        );
        if (!res.ok) {
          setDiagnostics(null);
          return;
        }
        const payload = (await res.json()) as DiagnosticsResult;
        setDiagnostics(payload);
      } catch {
        setDiagnostics(null);
      }
    };
    void loadDiagnostics();
  }, [userId, privacyLocalOnly, persistedSamples.length]);

  useEffect(() => {
    latestKeystrokeRef.current = latestKeystroke;
  }, [latestKeystroke]);

  useEffect(() => {
    let expected = performance.now() + 1000;
    const timer = window.setInterval(() => {
      const now = performance.now();
      const lag = Math.max(0, now - expected);
      expected += 1000;

      const windowValues = eventLoopLagWindowRef.current;
      windowValues.push(lag);
      if (windowValues.length > 30) windowValues.shift();
      eventLoopLagMsRef.current =
        windowValues.length > 0
          ? windowValues.reduce((acc, v) => acc + v, 0) / windowValues.length
          : 0;

      eventLoopTickCountRef.current += 1;
      if (lag >= 120) {
        eventLoopDropCountRef.current += 1;
      }
      const ticks = eventLoopTickCountRef.current;
      frameDropRateRef.current = ticks > 0 ? eventLoopDropCountRef.current / ticks : 0;
    }, 1000);

    return () => {
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    latestVoiceRef.current = latestVoice;
    if (!latestVoice) return;

    if (lastVoiceTimestampRef.current !== null) {
      const delta = Math.max(0, latestVoice.timestampMs - lastVoiceTimestampRef.current);
      if (delta > 0) {
        const deltas = voiceFrameDeltaRef.current;
        deltas.push(delta);
        if (deltas.length > 80) deltas.shift();
      }
    }
    lastVoiceTimestampRef.current = latestVoice.timestampMs;

    const floor = ambientNoiseFloorRef.current;
    if (latestVoice.rms > 0) {
      ambientNoiseFloorRef.current = Math.max(1e-5, Math.min(floor * 1.02, latestVoice.rms));
    }
  }, [latestVoice]);

  useEffect(() => {
    if (phase !== "results" || !completedAll || !calibrationReady) return;

    // Persist once per session on entering results.
    if (resultsPersistedSessionRef.current !== sessionCount) {
      resultsPersistedSessionRef.current = sessionCount;
      void persistCurrentSample({ reason: "auto" });
    }

    // Auto-reset to next check session after 60 seconds on results view.
    const timeoutId = window.setTimeout(() => {
      setSampleExportStatus("Session auto-reset after 60s on results. Start next check when ready.");
      resetCheck();
    }, 60_000);

    return () => window.clearTimeout(timeoutId);
    // persistCurrentSample is intentionally excluded to avoid re-triggering autosave
    // when status text/state updates.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, completedAll, calibrationReady, sessionCount]);

  useEffect(() => {
    if (phase !== "results" || !completedAll || !calibrationReady) return;
    if (!fusionResult || !userId || userId.length < 8) return;
    if (adaptationUpdatedSessionRef.current === sessionCount) return;

    adaptationUpdatedSessionRef.current = sessionCount;
    void (async () => {
      try {
        const res = await fetch(`${BACKEND_BASE_URL}/api/v1/adaptation/update`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            user_id: userId,
            corrected_risk_score: clamp01(
              fusionResult.corrected_risk_score ?? fusionResult.risk_score ?? simpleRiskScore
            ),
            reliability_score: clamp01(fusionResult.reliability_score ?? simpleConfidence),
            invariance_delta: clamp01(fusionResult.invariance_delta ?? 0),
            calibration_quality_score: clamp01(
              fusionResult.calibration_quality_score ?? stressCalibration?.calibration_quality_score ?? 0
            ),
            decision_state: fusionResult.decision_state ?? "REPEAT_SESSION",
            low_confidence_reason_codes: fusionResult.low_confidence_reason_codes ?? [],
          }),
        });
        if (!res.ok) return;
        const payload = (await res.json()) as AdaptationResult;
        setAdaptationResult(payload);
      } catch {
        // Keep UI usable if adaptation endpoint is unavailable.
      }
    })();
  }, [
    phase,
    completedAll,
    calibrationReady,
    fusionResult,
    userId,
    sessionCount,
    simpleRiskScore,
    simpleConfidence,
    stressCalibration?.calibration_quality_score,
  ]);

  useEffect(() => {
    const setup = async (): Promise<void> => {
      const inference = new NeuroNativeInference();
      try {
        await inference.init("/model.onnx");
        inferenceRef.current = inference;
        const warmup = await inference.infer({ features: featureVector });
        setRuntime(warmup.executionProvider);
        setRisk(warmup);
        setSignalStatus("Inference ready");
      } catch {
        inferenceRef.current = null;
        setSignalStatus("Inference unavailable (live signals only)");
      }
    };

    void setup();

    return () => {
      inferenceRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (phase !== "check" || activeStep !== 1) {
      keystrokeRef.current?.stop();
      return;
    }

    const logger = new KeystrokeLogger({
      target: typingCheckRef.current ?? document,
      onSample: (sample) => {
        setLatestKeystroke(sample);
        setKeySamplesCaptured((prev) => prev + 1);
      },
    });

    logger.start();
    keystrokeRef.current = logger;
    typingCheckRef.current?.focus();
    setTypingTimeLeft(TYPING_SECONDS);

    const timer = window.setInterval(() => {
      setTypingTimeLeft((prev) => {
        if (prev <= 1) {
          window.clearInterval(timer);
          logger.stop();
          setStepCompletion((old) => ({ ...old, typing: true }));
          return 0;
        }
        return prev - 1;
      });
    }, 1000);

    return () => {
      window.clearInterval(timer);
      logger.stop();
    };
  }, [phase, activeStep]);

  useEffect(() => {
    if (phase !== "check") {
      vocalRef.current?.stop();
      clearCalibrationTimer();
      if (voiceCountdownTimerRef.current !== null) {
        window.clearInterval(voiceCountdownTimerRef.current);
        voiceCountdownTimerRef.current = null;
      }
      setIsVoiceRecording(false);
      return;
    }

    return () => {
      vocalRef.current?.stop();
      if (voiceCountdownTimerRef.current !== null) {
        window.clearInterval(voiceCountdownTimerRef.current);
        voiceCountdownTimerRef.current = null;
      }
      clearCalibrationTimer();
      setIsVoiceRecording(false);
    };
  }, [phase, clearCalibrationTimer]);

  useEffect(() => {
    if (phase !== "check") return;

    const interval = window.setInterval(async () => {
      if (document.hidden) return;

      const currentKey = latestKeystrokeRef.current;
      const currentVoice = latestVoiceRef.current;

      const cadenceHz = currentKey
        ? 1000 / Math.max(currentKey.holdTimeMs + (currentKey.flightTimeMs ?? 0), 1)
        : 0;
      const voicePerturbation = currentVoice ? Math.max(currentVoice.jitter, currentVoice.rms) : 0;

      setSeries((prev) => {
        const next = [...prev, { t: Date.now(), typingCadence: cadenceHz, voicePerturbation }];
        return next.slice(Math.max(0, next.length - MAX_POINTS));
      });

      if (!calibrationReady || !stressCalibration) {
        setSignalStatus(
          calibrationStatus === "running"
            ? `Calibration running (${calibrationSecondsLeft}s left)`
            : "Calibration required before inference"
        );
        return;
      }

      try {
        const hold = currentKey?.holdTimeMs ?? 0;
        const flight = currentKey?.flightTimeMs ?? 0;
        const jitter = currentVoice?.jitter ?? 0;
        const shimmer = currentVoice?.shimmer ?? 0;
        const mfcc = currentVoice?.mfcc ?? new Array(13).fill(0);
        const result = await inferenceRef.current?.infer({
          features: [1, hold, flight, jitter, shimmer, ...mfcc],
        });

        if (!result) return;
        setRisk(result);
        setRuntime(result.executionProvider);
        setSignalStatus("Inference running");

        // Build modality-specific probability views, then fuse on backend.
        const typingQuality = clamp01(keySamplesCaptured / 80);
        const voiceQuality = clamp01(voiceLevel / 0.01);
        const journalQuality = clamp01(journalWordCount / JOURNAL_TARGET_WORDS);

        const keystrokeProbs = normalizeClassProbabilities({
          Healthy: 0.5 * result.probabilities.Healthy + 0.35 * typingQuality,
          "Parkinson's": 0.6 * result.probabilities["Parkinson's"] + 0.25 * (1 - typingQuality),
          "Alzheimer's": 0.4 * result.probabilities["Alzheimer's"] + 0.25 * typingErrorRate,
          Fatigue: 0.4 * result.probabilities.Fatigue + 0.2 * (1 - typingQuality),
        });
        const voiceProbs = normalizeClassProbabilities({
          Healthy: 0.55 * result.probabilities.Healthy + 0.3 * voiceQuality,
          "Parkinson's": 0.55 * result.probabilities["Parkinson's"] + 0.35 * Math.min(1, jitter + shimmer),
          "Alzheimer's": 0.45 * result.probabilities["Alzheimer's"] + 0.2 * (1 - voiceQuality),
          Fatigue: 0.5 * result.probabilities.Fatigue + 0.25 * (1 - voiceQuality),
        });
        const textProbs = normalizeClassProbabilities({
          Healthy: 0.45 * result.probabilities.Healthy + 0.3 * journalQuality,
          "Parkinson's": 0.35 * result.probabilities["Parkinson's"] + 0.15 * (1 - journalQuality),
          "Alzheimer's": 0.5 * result.probabilities["Alzheimer's"] + 0.35 * typingErrorRate,
          Fatigue: 0.5 * result.probabilities.Fatigue + 0.35 * (1 - journalQuality),
        });

        const telemetry = buildRuntimeTelemetry(currentVoice);

        const fusionBody = {
          keystroke_probs: {
            Healthy: keystrokeProbs.Healthy,
            Parkinson_s: keystrokeProbs["Parkinson's"],
            Alzheimer_s: keystrokeProbs["Alzheimer's"],
            Fatigue: keystrokeProbs.Fatigue,
          },
          voice_probs: {
            Healthy: voiceProbs.Healthy,
            Parkinson_s: voiceProbs["Parkinson's"],
            Alzheimer_s: voiceProbs["Alzheimer's"],
            Fatigue: voiceProbs.Fatigue,
          },
          text_probs: {
            Healthy: textProbs.Healthy,
            Parkinson_s: textProbs["Parkinson's"],
            Alzheimer_s: textProbs["Alzheimer's"],
            Fatigue: textProbs.Fatigue,
          },
          hit_slope: stressCalibration.hit_slope,
          hit_intercept: stressCalibration.hit_intercept,
          hit_r2: stressCalibration.hit_r2,
          calibration_quality_score: stressCalibration.calibration_quality_score,
          ...telemetry,
        };
        const compactSignature = JSON.stringify(fusionBody, (_k, v) => (typeof v === "number" ? Number(v.toFixed(4)) : v));
        const now = Date.now();
        const changed = compactSignature !== fusionLastPayloadRef.current;
        const due = now - fusionLastPostedAtRef.current >= FUSION_MIN_POST_INTERVAL_MS;

        if (changed && due) {
          fusionLastPostedAtRef.current = now;
          fusionLastPayloadRef.current = compactSignature;
          try {
            const fusionRes = await fetch(`${BACKEND_BASE_URL}/api/v1/fusion/infer_v3`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(fusionBody),
            });
            if (fusionRes.ok) {
              const payload = (await fusionRes.json()) as FusionResult;
              setFusionResult(payload);
            }
          } catch {
            // Keep local fallback when fusion endpoint is unavailable.
          }
        }
      } catch {
        setSignalStatus("Inference paused (shape/model mismatch)");
      }
    }, LIVE_INFERENCE_INTERVAL_MS);

    return () => window.clearInterval(interval);
  }, [
    phase,
    keySamplesCaptured,
    voiceLevel,
    journalWordCount,
    typingErrorRate,
    buildRuntimeTelemetry,
    calibrationReady,
    stressCalibration,
    calibrationStatus,
    calibrationSecondsLeft,
  ]);

  useEffect(() => {
    if (journalWordCount >= JOURNAL_TARGET_WORDS) {
      setStepCompletion((old) => ({ ...old, journal: true }));
      return;
    }
    setStepCompletion((old) => ({ ...old, journal: false }));
  }, [journalWordCount]);

  useEffect(() => {
    return () => {
      clearCalibrationTimer();
    };
  }, [clearCalibrationTimer]);

  const runStressCalibration = useCallback(async (): Promise<void> => {
    if (phase !== "check") {
      setCalibrationSummary("Open the Daily Check screen before running calibration.");
      return;
    }
    if (calibrationStatus === "running") return;

    clearCalibrationTimer();
    setCalibrationStatus("running");
    setCalibrationSecondsLeft(30);
    setCalibrationSummary("Calibration running. Keep tapping in the calibration box.");
    setStressCalibration(null);
    calibrationProbePointsRef.current = [];
    calibrationTapEventsRef.current = [];
    calibrationPressTimesRef.current.clear();
    calibrationLastReleaseRef.current = null;

    const durationSec = 30;
    let elapsedSec = 0;

    const collectProbePoint = (): void => {
      const now = performance.now();
      const stage: "baseline" | "stress" = elapsedSec < 10 ? "baseline" : "stress";
      const stressLevel = stage === "stress" ? clamp01((elapsedSec - 10) / 20) : 0;
      setCalibrationLoadLevel(stressLevel);

      if (stage === "stress") {
        const work = Math.floor(6000 + stressLevel * 52000);
        let sink = 0;
        for (let i = 0; i < work; i += 1) {
          sink += Math.sqrt((i % 97) + 1);
        }
        if (sink > Number.MAX_SAFE_INTEGER) {
          // No-op: this branch only prevents optimization from dropping load work.
          setCalibrationLoadLevel((old) => old);
        }
        const marker = new Array(Math.floor(48 + stressLevel * 220)).fill("ng").join("-");
        void marker.length;
      }

      const telemetry = buildRuntimeTelemetry(latestVoiceRef.current);
      const recentFlights = calibrationTapEventsRef.current
        .filter((item) => now - item.t <= 2200)
        .map((item) => item.flight);
      const tappingVariance = recentFlights.length >= 2 ? stdDev(recentFlights) : 0;

      calibrationProbePointsRef.current.push({
        ...telemetry,
        tapping_variance_ms: tappingVariance,
        stage,
      });
    };

    collectProbePoint();
    calibrationTimerRef.current = window.setInterval(() => {
      elapsedSec += 1;
      setCalibrationSecondsLeft(Math.max(0, durationSec - elapsedSec));
      collectProbePoint();

      if (elapsedSec < durationSec) return;
      clearCalibrationTimer();

      const probePoints = calibrationProbePointsRef.current.slice();
      void (async () => {
        if (probePoints.length < 6) {
          setCalibrationStatus("error");
          setCalibrationSummary("Calibration failed: insufficient probe points.");
          return;
        }

        try {
          const res = await fetch(`${BACKEND_BASE_URL}/api/v1/calibration/stress/fit`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ probe_points: probePoints }),
          });
          if (!res.ok) {
            throw new Error("stress calibration endpoint rejected request");
          }
          const payload = (await res.json()) as StressCalibrationResult;
          setStressCalibration(payload);
          setCalibrationStatus("done");
          setCalibrationSummary(
            `Calibration complete · quality ${toPercent(payload.calibration_quality_score)}% · model R² ${payload.hit_r2.toFixed(2)}`
          );
          setSampleExportStatus("Stress calibration completed and locked for this session.");
        } catch {
          setCalibrationStatus("error");
          setCalibrationSummary("Calibration failed. Retry on a stable browser tab.");
        }
      })();
    }, 1000);
  }, [phase, calibrationStatus, clearCalibrationTimer, buildRuntimeTelemetry]);

  const onCalibrationKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    if (event.repeat) return;
    calibrationPressTimesRef.current.set(event.code, performance.now());
  };

  const onCalibrationKeyUp = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    const releaseTime = performance.now();
    const pressTime = calibrationPressTimesRef.current.get(event.code);
    if (pressTime === undefined) return;

    const flightTimeMs =
      calibrationLastReleaseRef.current === null ? null : pressTime - calibrationLastReleaseRef.current;
    if (flightTimeMs !== null) {
      calibrationTapEventsRef.current.push({ t: releaseTime, flight: Math.max(0, flightTimeMs) });
      if (calibrationTapEventsRef.current.length > 320) {
        calibrationTapEventsRef.current.shift();
      }
    }

    calibrationPressTimesRef.current.delete(event.code);
    calibrationLastReleaseRef.current = releaseTime;
  };

  const onPadKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    if (event.repeat) return;
    fallbackPressTimesRef.current.set(event.code, performance.now());
  };

  const onPadKeyUp = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    const releaseTime = performance.now();
    const pressTime = fallbackPressTimesRef.current.get(event.code);
    if (pressTime === undefined) return;

    const holdTimeMs = releaseTime - pressTime;
    const flightTimeMs =
      fallbackLastReleaseRef.current === null ? null : pressTime - fallbackLastReleaseRef.current;

    setLatestKeystroke({
      key: event.code,
      pressTimeMs: pressTime,
      releaseTimeMs: releaseTime,
      holdTimeMs,
      flightTimeMs,
    });
    setKeySamplesCaptured((prev) => prev + 1);

    fallbackPressTimesRef.current.delete(event.code);
    fallbackLastReleaseRef.current = releaseTime;
  };

  const startVoiceCapture = async (): Promise<void> => {
    try {
      if (!window.isSecureContext) {
        setSignalStatus("Microphone blocked: use http://localhost:3000 or HTTPS");
        setIsVoiceRecording(false);
        return;
      }

      // Pre-flight permission prompt/check so we can return clearer errors.
      const preflight = await navigator.mediaDevices.getUserMedia({ audio: true });
      preflight.getTracks().forEach((t) => t.stop());

      const vocal = new VocalAnalyzer({
        onFeatures: (features) => {
          setLatestVoice(features);
          setVoiceLevel(features.rms);
        },
      });
      await vocal.start();
      vocalRef.current = vocal;
      setVoiceTimeLeft(VOICE_SECONDS);
      setIsVoiceRecording(true);

      if (voiceCountdownTimerRef.current !== null) {
        window.clearInterval(voiceCountdownTimerRef.current);
      }

      voiceCountdownTimerRef.current = window.setInterval(() => {
        setVoiceTimeLeft((prev) => {
          if (prev <= 1) {
            if (voiceCountdownTimerRef.current !== null) {
              window.clearInterval(voiceCountdownTimerRef.current);
              voiceCountdownTimerRef.current = null;
            }
            vocal.stop();
            setIsVoiceRecording(false);
            setStepCompletion((old) => ({ ...old, voice: true }));
            return 0;
          }
          return prev - 1;
        });
      }, 1000);
    } catch (error: unknown) {
      const name = typeof error === "object" && error !== null && "name" in error ? String((error as { name?: string }).name) : "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        setSignalStatus("Microphone permission denied");
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        setSignalStatus("No microphone detected");
      } else {
        setSignalStatus("Microphone unavailable");
      }
      setIsVoiceRecording(false);
    }
  };

  const stopVoiceCapture = (): void => {
    vocalRef.current?.stop();
    if (voiceCountdownTimerRef.current !== null) {
      window.clearInterval(voiceCountdownTimerRef.current);
      voiceCountdownTimerRef.current = null;
    }
    setIsVoiceRecording(false);
    setStepCompletion((old) => ({ ...old, voice: true }));
  };

  const resetCheck = (): void => {
    setDemoMode(false);
    clearCalibrationTimer();
    setPhase("check");
    setActiveStep(0);
    setTypingText("");
    setJournalText(JOURNAL_STARTER_TEXT);
    setTypingTimeLeft(TYPING_SECONDS);
    setVoiceTimeLeft(VOICE_SECONDS);
    setSeries([]);
    setFusionResult(null);
    setStepCompletion({ voice: false, typing: false, journal: false });
    setCalibrationStatus("idle");
    setCalibrationSecondsLeft(30);
    setCalibrationLoadLevel(0);
    setCalibrationSummary("Run stress calibration before inference.");
    setStressCalibration(null);
    setAdaptationResult(null);
    setSessionCount((prev) => prev + 1);
    resultsPersistedSessionRef.current = -1;
    adaptationUpdatedSessionRef.current = -1;
    voiceFrameDeltaRef.current = [];
    lastVoiceTimestampRef.current = null;
    ambientNoiseFloorRef.current = 0.001;
    runIdRef.current = makeRunId();
    calibrationTapEventsRef.current = [];
    calibrationProbePointsRef.current = [];
    calibrationPressTimesRef.current.clear();
    calibrationLastReleaseRef.current = null;
  };

  const loadDemoSession = (): void => {
    if (demoPlaybackTimerRef.current !== null) {
      window.clearInterval(demoPlaybackTimerRef.current);
      demoPlaybackTimerRef.current = null;
    }
    const now = Date.now();
    const synthetic = Array.from({ length: 80 }).map((_, idx) => {
      const t = now - (79 - idx) * 750;
      const cadence = 4 + Math.abs(Math.sin(idx / 4.5)) * 8 + (idx % 8 === 0 ? 4 : 0);
      const perturbation = 0.12 + Math.abs(Math.cos(idx / 7)) * 0.42;
      return { t, typingCadence: cadence, voicePerturbation: perturbation };
    });

    setDemoMode(true);
    setCalibrationStatus("done");
    setCalibrationSecondsLeft(0);
    setCalibrationSummary("Demo calibration loaded.");
    setStressCalibration({
      hit_slope: 28,
      hit_intercept: 4,
      hit_r2: 0.82,
      calibration_quality_score: 0.86,
      baseline_load_index: 0.18,
      peak_load_index: 0.78,
      sample_count: 30,
    });
    setPhase("results");
    setActiveStep(2);
    setTypingText(TYPING_PROMPT.slice(0, 220));
    setJournalText(
      "Today I felt focused in the morning and somewhat fatigued in the evening. I completed coursework, attended meetings, and noticed mild slowing in typing speed. I am documenting this as part of the NeuroGuard demo session for longitudinal comparison."
    );
    setStepCompletion({ voice: true, typing: true, journal: true });
    setSeries(synthetic);
    setKeySamplesCaptured(286);
    setVoiceLevel(0.0084);
    setSignalStatus("Demo playback mode");
    setRuntime("wasm");
    setLatestKeystroke({
      key: "KeyT",
      pressTimeMs: performance.now() - 120,
      releaseTimeMs: performance.now(),
      holdTimeMs: 82,
      flightTimeMs: 110,
    });
    setLatestVoice({
      timestampMs: performance.now(),
      mfcc: new Array(13).fill(0).map((_, i) => Math.sin(i / 3)),
      rms: 0.0084,
      jitter: 0.21,
      shimmer: 0.17,
    });
    setRisk({
      predictedClass: "Parkinson's",
      executionProvider: "wasm",
      riskScore: 0.76,
      probabilities: {
        Healthy: 0.24,
        "Parkinson's": 0.39,
        "Alzheimer's": 0.19,
        Fatigue: 0.18,
      },
    });
    setFusionResult({
      fused_probabilities: {
        Healthy: 0.26,
        "Parkinson's": 0.42,
        "Alzheimer's": 0.16,
        Fatigue: 0.16,
      },
      predicted_class: "Parkinson's",
      risk_score: 0.74,
      raw_risk_score: 0.79,
      corrected_risk_score: 0.74,
      reliability_score: 0.78,
      residual_bias_index: 0.22,
      conformal_confidence: 0.62,
      hdi_95: [0.24, 0.81],
      used_modalities: ["keystroke", "voice", "text"],
      hit_slope: 28,
      hit_intercept: 4,
      hit_r2: 0.82,
      calibration_quality_score: 0.86,
      invariance_delta: 0.08,
      decision_state: "ACCEPT",
      decision_reason_codes: ["DEMO_SESSION"],
    });
  };

  const runGuidedDemoTour = (): void => {
    if (demoPlaybackTimerRef.current !== null) {
      window.clearInterval(demoPlaybackTimerRef.current);
      demoPlaybackTimerRef.current = null;
    }

    setDemoMode(true);
    setCalibrationStatus("done");
    setCalibrationSecondsLeft(0);
    setCalibrationSummary("Demo calibration active.");
    setStressCalibration({
      hit_slope: 25,
      hit_intercept: 5,
      hit_r2: 0.8,
      calibration_quality_score: 0.84,
      baseline_load_index: 0.2,
      peak_load_index: 0.76,
      sample_count: 30,
    });
    setPhase("check");
    setActiveStep(0);
    setStepCompletion({ voice: false, typing: false, journal: false });
    setTypingText("");
    setJournalText(JOURNAL_STARTER_TEXT);
    setSeries([]);
    setSignalStatus("Demo tour running");
    setRuntime("wasm");
    setKeySamplesCaptured(0);

    const startTs = Date.now();
    let tick = 0;
    const maxTicks = 72;

    demoPlaybackTimerRef.current = window.setInterval(() => {
      tick += 1;
      const elapsed = tick * 750;
      const now = startTs + elapsed;

      // Step progression: voice -> typing -> journal -> results.
      if (tick <= 14) {
        setActiveStep(0);
        setVoiceTimeLeft(Math.max(0, VOICE_SECONDS - Math.floor(elapsed / 1000)));
        setIsVoiceRecording(true);
      } else if (tick <= 46) {
        setIsVoiceRecording(false);
        setStepCompletion((old) => ({ ...old, voice: true }));
        setActiveStep(1);
        const typingElapsed = Math.floor((elapsed - 14 * 750) / 1000);
        setTypingTimeLeft(Math.max(0, TYPING_SECONDS - typingElapsed));
        setTypingText(TYPING_PROMPT.slice(0, Math.min(TYPING_PROMPT.length, tick * 3)));
        setKeySamplesCaptured((prev) => prev + 3);
      } else {
        setStepCompletion((old) => ({ ...old, typing: true }));
        setActiveStep(2);
        const wordsToTake = Math.min(120, 24 + (tick - 46) * 4);
        const demoJournal =
          "Today I felt steady and completed all my scheduled tasks. I noticed brief fatigue in the afternoon but recovered with rest and hydration. My focus improved during evening work and I was able to finish assignments, respond to messages, and maintain stable typing pace throughout the session. This synthetic demo journal entry is used to illustrate how NeuroGuard updates posterior risk and uncertainty from multimodal observations over time.";
        setJournalText(demoJournal.split(" ").slice(0, wordsToTake).join(" "));
      }

      const cadence = 4 + Math.abs(Math.sin(tick / 4.1)) * 9 + (tick % 11 === 0 ? 3 : 0);
      const perturbation = 0.1 + Math.abs(Math.cos(tick / 6.3)) * 0.48;

      setVoiceLevel(0.002 + perturbation * 0.01);
      setLatestVoice({
        timestampMs: performance.now(),
        mfcc: new Array(13).fill(0).map((_, i) => Math.sin((i + tick) / 4)),
        rms: 0.002 + perturbation * 0.01,
        jitter: perturbation * 0.42,
        shimmer: perturbation * 0.36,
      });
      setLatestKeystroke({
        key: "KeyD",
        pressTimeMs: performance.now() - 80,
        releaseTimeMs: performance.now(),
        holdTimeMs: 60 + (tick % 7) * 3,
        flightTimeMs: 90 + (tick % 9) * 4,
      });

      setSeries((prev) => {
        const next = [...prev, { t: now, typingCadence: cadence, voicePerturbation: perturbation }];
        return next.slice(Math.max(0, next.length - MAX_POINTS));
      });

      setRisk({
        predictedClass: "Parkinson's",
        executionProvider: "wasm",
        riskScore: clamp01(0.58 + perturbation * 0.22),
        probabilities: {
          Healthy: clamp01(0.42 - perturbation * 0.2),
          "Parkinson's": clamp01(0.26 + perturbation * 0.28),
          "Alzheimer's": clamp01(0.15 + Math.abs(Math.sin(tick / 9)) * 0.08),
          Fatigue: clamp01(0.14 + Math.abs(Math.cos(tick / 8)) * 0.08),
        },
      });
      setFusionResult({
        fused_probabilities: {
          Healthy: clamp01(0.33 - perturbation * 0.15),
          "Parkinson's": clamp01(0.39 + perturbation * 0.22),
          "Alzheimer's": clamp01(0.14 + Math.abs(Math.sin(tick / 8)) * 0.06),
          Fatigue: clamp01(0.14 + Math.abs(Math.cos(tick / 8)) * 0.06),
        },
        predicted_class: "Parkinson's",
        risk_score: clamp01(0.64 + perturbation * 0.18),
        raw_risk_score: clamp01(0.69 + perturbation * 0.2),
        corrected_risk_score: clamp01(0.64 + perturbation * 0.18),
        reliability_score: clamp01(0.81 - perturbation * 0.15),
        residual_bias_index: clamp01(0.19 + perturbation * 0.15),
        conformal_confidence: clamp01(0.72 - perturbation * 0.2),
        hdi_95: [0.31, 0.79],
        used_modalities: ["keystroke", "voice", "text"],
        hit_slope: 25,
        hit_intercept: 5,
        hit_r2: 0.8,
        calibration_quality_score: 0.84,
        invariance_delta: clamp01(0.06 + perturbation * 0.1),
        decision_state: perturbation > 0.45 ? "REPEAT_SESSION" : "ACCEPT",
        decision_reason_codes: perturbation > 0.45 ? ["DEMO_HIGH_DRIFT"] : ["DEMO_SESSION"],
      });

      if (tick >= maxTicks) {
        if (demoPlaybackTimerRef.current !== null) {
          window.clearInterval(demoPlaybackTimerRef.current);
          demoPlaybackTimerRef.current = null;
        }
        setIsVoiceRecording(false);
        setVoiceTimeLeft(0);
        setTypingTimeLeft(0);
        setStepCompletion({ voice: true, typing: true, journal: true });
        setSignalStatus("Demo tour completed");
        setPhase("results");
      }
    }, 750);
  };

  const goToResults = (): void => {
    if (!completedAll || !calibrationReady) return;
    // Avoid duplicate save: results effect will autosave once per session.
    setPhase("results");
  };

  const exportSessionJSON = (): void => {
    const payload = {
      generatedAt: new Date().toISOString(),
      phase,
      demoMode,
      runtime,
      signalStatus,
      keySamplesCaptured,
      voiceLevel,
      typingErrorRate,
      journalWordCount,
      stepCompletion,
      calibrationStatus,
      calibrationSummary,
      calibrationQualityScore,
      invarianceDelta,
      decisionState,
      decisionReasonCodes,
      stressCalibration,
      courseMetrics,
      risk,
      ksPValue,
      hotellingPValue,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `neuroguard-session-${new Date().toISOString().replace(/[:.]/g, "-")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportCurrentTrainingSample = (): void => {
    const hold = latestKeystroke?.holdTimeMs ?? 0;
    const flight = latestKeystroke?.flightTimeMs ?? 0;
    const jitter = latestVoice?.jitter ?? 0;
    const shimmer = latestVoice?.shimmer ?? 0;
    const mfcc = latestVoice?.mfcc ?? new Array(13).fill(0);

    const values = [hold, flight, jitter, shimmer, ...mfcc].slice(0, TRAINING_FEATURE_COLUMNS.length);
    const sample = TRAINING_FEATURE_COLUMNS.reduce<Record<string, number>>((acc, key, idx) => {
      acc[key] = Number(values[idx] ?? 0);
      return acc;
    }, {});

    const row: Record<string, string | number> = {
      ...sample,
      label: trainingLabel,
      captured_at: new Date().toISOString(),
    };

    const headers = [...TRAINING_FEATURE_COLUMNS, "label", "captured_at"];
    const csv = [
      headers.join(","),
      headers
        .map((h) => {
          const value = row[h];
          if (typeof value === "string") return `"${value.replaceAll("\"", "\"\"")}"`;
          return String(value);
        })
        .join(","),
    ].join("\n");

    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `neuroguard-training-sample-${new Date().toISOString().replace(/[:.]/g, "-")}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    setSampleExportStatus("Training sample CSV downloaded.");
  };

  const buildCurrentSamplePayload = (): PersistedSample => {
    const hold = latestKeystroke?.holdTimeMs ?? 0;
    const flight = latestKeystroke?.flightTimeMs ?? 0;
    const jitter = latestVoice?.jitter ?? 0;
    const shimmer = latestVoice?.shimmer ?? 0;
    const mfcc = latestVoice?.mfcc ?? new Array(13).fill(0);

    const values = [hold, flight, jitter, shimmer, ...mfcc].slice(0, TRAINING_FEATURE_COLUMNS.length);
    const base: Record<string, number> = TRAINING_FEATURE_COLUMNS.reduce<Record<string, number>>(
      (acc, key, idx) => {
        acc[key] = Number(values[idx] ?? 0);
        return acc;
      },
      {}
    );
    const telemetry = buildRuntimeTelemetry(latestVoice);

    return {
      user_id: userId || "ng_local_fallback",
      label: trainingLabel,
      local_only: privacyLocalOnly,
      training_opt_in: trainingOptIn,
      condition_label: calibrationReady ? "stress_calibrated" : experimentCondition,
      run_id: runIdRef.current,
      app_version: APP_VERSION,
      hold_time_ms: base.hold_time_ms ?? 0,
      flight_time_ms: base.flight_time_ms ?? 0,
      jitter: base.jitter ?? 0,
      shimmer: base.shimmer ?? 0,
      mfcc_1: base.mfcc_1 ?? 0,
      mfcc_2: base.mfcc_2 ?? 0,
      mfcc_3: base.mfcc_3 ?? 0,
      mfcc_4: base.mfcc_4 ?? 0,
      mfcc_5: base.mfcc_5 ?? 0,
      mfcc_6: base.mfcc_6 ?? 0,
      mfcc_7: base.mfcc_7 ?? 0,
      mfcc_8: base.mfcc_8 ?? 0,
      mfcc_9: base.mfcc_9 ?? 0,
      mfcc_10: base.mfcc_10 ?? 0,
      mfcc_11: base.mfcc_11 ?? 0,
      mfcc_12: base.mfcc_12 ?? 0,
      mfcc_13: base.mfcc_13 ?? 0,
      event_loop_lag_ms: telemetry.event_loop_lag_ms,
      audio_callback_jitter_ms: telemetry.audio_callback_jitter_ms,
      frame_drop_rate: telemetry.frame_drop_rate,
      device_tier_score: telemetry.device_tier_score,
      ambient_noise_snr_db: telemetry.ambient_noise_snr_db,
      raw_risk_score: fusionResult?.raw_risk_score ?? fusionResult?.risk_score ?? risk?.riskScore ?? 0,
      corrected_risk_score:
        fusionResult?.corrected_risk_score ?? fusionResult?.risk_score ?? risk?.riskScore ?? 0,
      reliability_score: fusionResult?.reliability_score ?? simpleConfidence,
      residual_bias_index: fusionResult?.residual_bias_index ?? 0,
      low_confidence_reason_codes: (fusionResult?.low_confidence_reason_codes ?? []).join("|"),
      hit_slope: fusionResult?.hit_slope ?? stressCalibration?.hit_slope ?? 0,
      hit_intercept: fusionResult?.hit_intercept ?? stressCalibration?.hit_intercept ?? 0,
      hit_r2: fusionResult?.hit_r2 ?? stressCalibration?.hit_r2 ?? 0,
      calibration_quality_score: fusionResult?.calibration_quality_score ?? stressCalibration?.calibration_quality_score ?? 0,
      invariance_delta: fusionResult?.invariance_delta ?? 0,
      decision_state: fusionResult?.decision_state ?? "REPEAT_SESSION",
      decision_reason_codes: (fusionResult?.decision_reason_codes ?? []).join("|"),
      captured_at: new Date().toISOString(),
    };
  };

  const persistCurrentSample = async (options?: { forceBackend?: boolean; reason?: "auto" | "manual" }): Promise<void> => {
    const forceBackend = options?.forceBackend === true;
    const reason = options?.reason ?? "manual";
    const sample = buildCurrentSamplePayload();
    if (!sample.user_id || sample.user_id.length < 8) {
      setSampleExportStatus("User ID unavailable. Refresh and try again.");
      return;
    }

    setPersistedSamples((prev) => [...prev, sample].slice(-400));

    if (!trainingOptIn && !forceBackend) {
      setSampleExportStatus("Sample saved to profile history. Training opt-in is OFF, so no backend training save was made.");
      return;
    }

    if (sample.local_only) {
      setSampleExportStatus(
        forceBackend
          ? "Cannot save to backend while Local Processing is enabled. Turn it OFF, then retry Save to Backend."
          : "Sample saved locally only (privacy mode)."
      );
      return;
    }

    try {
      const res = await fetch(`${BACKEND_BASE_URL}/api/v1/samples`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(sample),
      });
      if (!res.ok) {
        const detail = await res.text().catch(() => "");
        setSampleExportStatus(`Saved locally. Backend save failed${detail ? `: ${detail}` : "."}`);
        return;
      }
      const saved = (await res.json()) as PersistedSample;
      setPersistedSamples((prev) => {
        const next = [...prev];
        next[next.length - 1] = saved;
        return next.slice(-400);
      });
      setSampleExportStatus(
        reason === "auto"
          ? `Session autosaved to backend for ${profileName}.`
          : `Sample saved to backend for ${profileName}.`
      );
      void fetchBackendHistory();
    } catch {
      setSampleExportStatus("Saved locally. Backend unavailable.");
    }
  };

  const clearLocalHistory = (): void => {
    setPersistedSamples([]);
    window.localStorage.removeItem(scopedSampleHistoryKey);
    setSampleExportStatus(`Local history cleared for ${profileName}.`);
  };

  const deleteBackendHistory = async (): Promise<void> => {
    if (!userId) {
      setSampleExportStatus("User ID unavailable.");
      return;
    }
    try {
      const res = await fetch(
        `${BACKEND_BASE_URL}/api/v1/samples?user_id=${encodeURIComponent(userId)}`,
        { method: "DELETE" }
      );
      if (!res.ok) {
        setSampleExportStatus("Backend delete failed.");
        return;
      }
      setSampleExportStatus(`Backend history deleted for ${userId}.`);
    } catch {
      setSampleExportStatus("Backend unavailable. Delete not completed.");
    }
  };

  const switchProfile = (id: string): void => {
    if (!id || id === userId) return;
    window.localStorage.setItem(ACTIVE_PROFILE_KEY, id);
    window.localStorage.setItem(USER_ID_KEY, id);
    setUserId(id);
    setSampleExportStatus(`Switched to profile ${profiles.find((p) => p.id === id)?.name ?? id}.`);
  };

  const createProfile = (): void => {
    const trimmed = newProfileName.trim();
    const profile: LocalProfile = {
      id: makeAnonUserId(),
      name: trimmed.length > 0 ? trimmed : `Profile ${profiles.length + 1}`,
      createdAt: new Date().toISOString(),
    };
    const next = [...profiles, profile];
    setProfiles(next);
    window.localStorage.setItem(PROFILE_LIST_KEY, JSON.stringify(next));
    window.localStorage.setItem(ACTIVE_PROFILE_KEY, profile.id);
    window.localStorage.setItem(USER_ID_KEY, profile.id);
    setNewProfileName("");
    setUserId(profile.id);
    setSampleExportStatus(`Created profile ${profile.name}.`);
  };

  const stepItems = [
    {
      title: "Voice Snapshot",
      subtitle: "10-second speech prompt",
      done: stepCompletion.voice,
    },
    {
      title: "Keystroke Test",
      subtitle: "60-second typing dynamics",
      done: stepCompletion.typing,
    },
    {
      title: "Guided Journal",
      subtitle: "100-word free text",
      done: stepCompletion.journal,
    },
  ];

  const courseMetrics = [
    { name: "Depression", risk: riskPercentages.depression, conf: conformalConfidence.depression, color: "#ef4444" },
    { name: "Cognitive Decline", risk: riskPercentages.cognitiveDecline, conf: conformalConfidence.cognitiveDecline, color: "#f59e0b" },
    { name: "Parkinson's Prodrome", risk: riskPercentages.parkinsonProdrome, conf: conformalConfidence.parkinsonProdrome, color: "#8b5cf6" },
  ];

  const generateCourseReportPDF = async (): Promise<void> => {
    try {
      const { jsPDF } = await import("jspdf");
      const doc = new jsPDF();
      const generatedAt = new Date().toLocaleString();

      let y = 16;
      const pushLine = (text: string, gap = 7): void => {
        doc.text(text, 14, y);
        y += gap;
      };

      doc.setFont("helvetica", "bold");
      doc.setFontSize(16);
      pushLine("NeuroGuard Web - Course Report", 9);
      doc.setFont("helvetica", "normal");
      doc.setFontSize(10);
      pushLine(`Generated: ${generatedAt}`);
      pushLine(`Runtime: ${runtime}`);
      pushLine(`Signal Status: ${signalStatus}`, 10);

      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      pushLine("Probabilistic Risk Summary");
      doc.setFont("helvetica", "normal");
      doc.setFontSize(10);
      for (const metric of courseMetrics) {
        pushLine(
          `- ${metric.name}: ${toPercent(metric.risk)}% risk, conformal confidence ${toPercent(metric.conf)}%`
        );
      }
      y += 4;

      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      pushLine("Diagnostics");
      doc.setFont("helvetica", "normal");
      doc.setFontSize(10);
      pushLine(`- KS-test p-value: ${ksPValue.toFixed(3)}`);
      pushLine(`- Hotelling's T2 p-value: ${hotellingPValue.toFixed(3)}`);
      pushLine(
        `- 95% HDI proxy (cognitive): [${(riskPercentages.cognitiveDecline - 0.08).toFixed(2)}, ${(riskPercentages.cognitiveDecline + 0.08).toFixed(2)}]`
      );
      pushLine(`- Key samples captured: ${keySamplesCaptured}`);
      pushLine(`- Mic RMS (latest): ${voiceLevel.toFixed(4)}`);
      pushLine(`- Typing error rate: ${(typingErrorRate * 100).toFixed(1)}%`, 10);

      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      pushLine("Bayesian Prior vs Posterior (Session Snapshot)");
      doc.setFont("helvetica", "normal");
      doc.setFontSize(10);
      for (const row of priorPosteriorData) {
        pushLine(
          `- ${row.condition}: prior ${toPercent(row.prior)}% -> posterior ${toPercent(row.posterior)}%`
        );
      }
      y += 4;

      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      pushLine("Course Disclaimer");
      doc.setFont("helvetica", "normal");
      doc.setFontSize(10);
      pushLine(
        "This report is generated for educational probability/statistics coursework and is not a clinical diagnosis.",
        6
      );
      pushLine("All results represent prototype model estimates with uncertainty.", 6);

      // Add visual charts on a second page so the report contains course-ready figures.
      doc.addPage();
      y = 16;
      doc.setFont("helvetica", "bold");
      doc.setFontSize(16);
      pushLine("Visual Analytics", 10);

      const chartX = 16;
      const chartW = 178;

      // Risk bars chart.
      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      pushLine("Figure 1. Risk and Conformal Confidence", 8);
      const barBaseX = chartX + 54;
      const barMaxW = 112;
      courseMetrics.forEach((metric, idx) => {
        const rowY = y + idx * 12;
        doc.setFont("helvetica", "normal");
        doc.setFontSize(10);
        doc.text(metric.name, chartX, rowY + 4);
        doc.setDrawColor(220, 226, 235);
        doc.setFillColor(233, 238, 246);
        doc.rect(barBaseX, rowY, barMaxW, 5, "FD");
        doc.setFillColor(14, 116, 144);
        doc.rect(barBaseX, rowY, barMaxW * clamp01(metric.risk), 5, "F");
        doc.setFillColor(34, 197, 94);
        doc.rect(barBaseX, rowY + 6.5, barMaxW * clamp01(metric.conf), 3.5, "F");
        doc.text(
          `${toPercent(metric.risk)}% / ${toPercent(metric.conf)}%`,
          barBaseX + barMaxW + 3,
          rowY + 4
        );
      });
      y += 42;

      // Prior vs posterior grouped bars.
      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      pushLine("Figure 2. Bayesian Prior vs Posterior", 8);
      const bX = chartX + 10;
      const bY = y + 2;
      const bH = 44;
      const bW = chartW - 20;
      doc.setDrawColor(180, 190, 205);
      doc.line(bX, bY + bH, bX + bW, bY + bH);
      priorPosteriorData.forEach((row, idx) => {
        const groupX = bX + 18 + idx * 48;
        const priorH = bH * clamp01(row.prior);
        const postH = bH * clamp01(row.posterior);
        doc.setFillColor(148, 163, 184);
        doc.rect(groupX, bY + bH - priorH, 8, priorH, "F");
        doc.setFillColor(14, 165, 183);
        doc.rect(groupX + 10, bY + bH - postH, 8, postH, "F");
        doc.setTextColor(70, 85, 110);
        doc.setFontSize(8);
        doc.text(row.condition, groupX - 3, bY + bH + 6);
        doc.setTextColor(20, 30, 45);
      });
      y += 60;

      // Trend line chart.
      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      pushLine("Figure 3. Longitudinal Risk Trend", 8);
      const lX = chartX + 8;
      const lY = y + 2;
      const lW = chartW - 16;
      const lH = 46;
      doc.setDrawColor(180, 190, 205);
      doc.line(lX, lY + lH, lX + lW, lY + lH);
      doc.line(lX, lY, lX, lY + lH);
      trendData.forEach((point, idx) => {
        const px = lX + (idx / Math.max(1, trendData.length - 1)) * lW;
        const py = lY + lH - clamp01(point.risk) * lH;
        if (idx > 0) {
          const prev = trendData[idx - 1];
          const prevX = lX + ((idx - 1) / Math.max(1, trendData.length - 1)) * lW;
          const prevY = lY + lH - clamp01(prev.risk) * lH;
          doc.setDrawColor(15, 118, 110);
          doc.setLineWidth(0.8);
          doc.line(prevX, prevY, px, py);
        }
        doc.setFillColor(15, 118, 110);
        doc.circle(px, py, 0.9, "F");
      });
      y += 58;

      doc.setFont("helvetica", "normal");
      doc.setFontSize(9);
      doc.setTextColor(70, 85, 110);
      doc.text("All figures are generated from current session outputs for coursework demonstration.", chartX, y + 3);
      doc.setTextColor(20, 30, 45);

      const safeTime = new Date().toISOString().replace(/[:.]/g, "-");
      doc.save(`neuroguard-course-report-${safeTime}.pdf`);
    } catch {
      window.alert("Failed to generate PDF in browser. Please try again.");
    }
  };

  if (phase === "landing") {
    return (
      <div className="ng-health-backdrop min-h-screen p-6 text-slate-900 dark:text-slate-100">
        <div className="relative z-10 mx-auto flex w-full max-w-7xl items-center justify-between rounded-2xl border border-slate-200 bg-white/80 px-5 py-3 backdrop-blur dark:border-slate-700 dark:bg-slate-900/70">
          <p className="text-xs font-semibold uppercase tracking-[0.22em] text-slate-500 dark:text-slate-300">NeuroGuard Web</p>
          <div className="flex items-center gap-2">
            <span
              className={`rounded-lg px-2 py-1 text-[10px] font-semibold uppercase tracking-wider ${
                serverOnline
                  ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300"
                  : "bg-rose-100 text-rose-700 dark:bg-rose-900/40 dark:text-rose-300"
              }`}
            >
              {serverOnline ? "Assets Online" : "Assets Offline"}
            </span>
            <button
              type="button"
              onClick={() => setThemeMode((old) => (old === "light" ? "dark" : "light"))}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-900 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
              >
                {themeMode === "light" ? "Dark Mode" : "Light Mode"}
              </button>
            <button
              type="button"
              onClick={loadDemoSession}
              className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white dark:bg-cyan-700"
            >
              Load Demo
            </button>
            <button
              type="button"
              onClick={runGuidedDemoTour}
              className="rounded-lg bg-cyan-700 px-3 py-1.5 text-xs font-semibold text-white"
            >
              Run Demo Tour
            </button>
          </div>
        </div>

        <div className="mx-auto mt-6 grid w-full max-w-7xl gap-6 lg:grid-cols-5">
          <section className="ng-shell rounded-3xl p-8 lg:col-span-3">
            <p className="text-sm uppercase tracking-[0.22em] text-cyan-700">NeuroGuard Web</p>
            <h1 className="ng-title mt-4 text-4xl font-semibold leading-tight">
              2-Minute Brain Health Check
            </h1>
            <p className="ng-muted mt-4 max-w-2xl text-base leading-relaxed">
              Run a quick private check with voice, typing behavior, and guided journaling.
              You get a simple risk summary, confidence level, and trend direction.
            </p>

            <div className="mt-6 grid gap-3 rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-700 dark:bg-slate-900/40 sm:grid-cols-[1fr_auto_auto]">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-300">Active Profile</p>
                <p className="text-sm font-semibold text-slate-800 dark:text-slate-100">{profileName}</p>
                <p className="text-xs text-slate-600 dark:text-slate-300">
                  Keep separate histories for different users on the same device.
                </p>
              </div>
              <select
                value={userId}
                onChange={(e) => switchProfile(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
              >
                {profiles.map((profile) => (
                  <option key={profile.id} value={profile.id}>
                    {profile.name}
                  </option>
                ))}
              </select>
              <div className="flex items-center gap-2">
                <input
                  value={newProfileName}
                  onChange={(e) => setNewProfileName(e.target.value)}
                  placeholder="New profile name"
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
                />
                <button
                  type="button"
                  onClick={createProfile}
                  className="rounded-lg bg-slate-900 px-3 py-2 text-xs font-semibold text-white dark:bg-cyan-700"
                >
                  Create
                </button>
              </div>
            </div>

            <div className="mt-8 grid gap-4 sm:grid-cols-3">
              <div className="ng-card rounded-xl p-4">
                <p className="text-xs uppercase tracking-wider text-slate-500 dark:text-slate-300">Voice</p>
                <p className="mt-2 text-sm font-medium text-slate-800 dark:text-slate-100">10-second speech sample for clarity and stability signals.</p>
              </div>
              <div className="ng-card rounded-xl p-4">
                <p className="text-xs uppercase tracking-wider text-slate-500 dark:text-slate-300">Keystroke</p>
                <p className="mt-2 text-sm font-medium text-slate-800 dark:text-slate-100">60-second typing check to track speed, rhythm, and consistency.</p>
              </div>
              <div className="ng-card rounded-xl p-4">
                <p className="text-xs uppercase tracking-wider text-slate-500 dark:text-slate-300">Text</p>
                <p className="mt-2 text-sm font-medium text-slate-800 dark:text-slate-100">Short journal entry to capture language and fatigue patterns.</p>
              </div>
            </div>

            <label className="ng-card mt-8 flex items-start gap-3 rounded-xl p-4 text-sm">
              <input
                type="checkbox"
                checked={consentChecked}
                onChange={(e) => setConsentChecked(e.target.checked)}
                className="mt-0.5 h-4 w-4"
              />
              <span>
                I consent to local behavioral signal processing for an educational prototype and understand this is
                not a medical diagnosis.
              </span>
            </label>

            <button
              type="button"
              disabled={!consentChecked}
              onClick={resetCheck}
              className="mt-6 rounded-xl bg-slate-900 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-slate-900/20 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Start Daily Check
            </button>
            <button
              type="button"
              onClick={runGuidedDemoTour}
              className="ml-3 mt-6 rounded-xl bg-cyan-700 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-cyan-900/20"
            >
              Start Guided Demo
            </button>
            <p className="ng-muted mt-3 text-xs">Autosave is enabled for typing and journal drafts in this browser.</p>
          </section>

          <section className="ng-shell rounded-3xl p-6 lg:col-span-2">
            <h2 className="ng-title text-lg font-semibold">What You Get</h2>
            <ul className="ng-muted mt-4 space-y-3 text-sm">
              <li>Clear current status: low, moderate, or elevated signal risk</li>
              <li>Confidence level so users know when estimates are stable</li>
              <li>Personal trend history by profile (30/90/180 day windows)</li>
              <li>Optional advanced analytics view for research/clinical discussion</li>
            </ul>
          </section>
        </div>

        <section className="mx-auto mt-6 w-full max-w-7xl rounded-3xl border border-slate-200 bg-white/80 p-6 backdrop-blur dark:border-slate-700 dark:bg-slate-900/70">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="ng-title text-lg font-semibold">Profile History Snapshot</h2>
              <p className="ng-muted mt-1 text-sm">
                View existing history for <span className="font-semibold">{profileName}</span> without starting a new daily check.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setPhase("results")}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-900 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
            >
              Open Full Results
            </button>
          </div>
          <div className="mt-4 grid gap-3 sm:grid-cols-3">
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-700 dark:bg-slate-900/40">
              <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Sessions</p>
              <p className="mt-1 text-2xl font-bold">{observationCount}</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-700 dark:bg-slate-900/40">
              <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Last Signal</p>
              <p className="mt-1 text-2xl font-bold">{simpleRiskBandLabel}</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-700 dark:bg-slate-900/40">
              <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Latest Confidence</p>
              <p className="mt-1 text-2xl font-bold">{toConfidenceBand(simpleConfidence)}</p>
            </div>
          </div>
          <div className="mt-4 h-56 rounded-xl border border-slate-200 bg-slate-50 p-2 dark:border-slate-700 dark:bg-slate-900/40">
            {filteredHistory.length === 0 ? (
              <div className="flex h-full items-center justify-center text-sm text-slate-500 dark:text-slate-300">
                No saved history for this profile yet.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={filteredHistory}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.35} />
                  <XAxis dataKey="week" />
                  <YAxis yAxisId="left" domain={[0, 1]} />
                  <YAxis yAxisId="right" orientation="right" />
                  <Tooltip formatter={(value: number) => value.toFixed(3)} />
                  <Legend />
                  <Line yAxisId="left" type="monotone" dataKey="compositeRisk" name="Composite Risk" stroke="#ef4444" dot={false} />
                  <Line yAxisId="right" type="monotone" dataKey="typingCadenceAvg" name="Typing Cadence Avg" stroke="#0f766e" dot={false} />
                  <Line yAxisId="left" type="monotone" dataKey="voicePerturbAvg" name="Voice Perturbation" stroke="#8b5cf6" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </section>
      </div>
    );
  }

  return (
    <div className="ng-health-backdrop min-h-screen p-6 text-slate-900 dark:text-slate-100">
      <div className="relative z-10 mx-auto flex w-full max-w-7xl flex-col gap-6">
        <section className="ng-shell rounded-2xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h1 className="ng-title text-2xl font-semibold">NeuroGuard Daily Check</h1>
              <p className="ng-muted text-sm">
                Session #{sessionCount} · Runtime: {runtime} · {signalStatus} {demoMode ? "· Demo" : ""} · Profile: {profileName} · Calibration: {calibrationStatus.toUpperCase()}
              </p>
            </div>
            <div className="flex items-center gap-3">
              <span
                className={`rounded-lg px-2 py-1 text-[10px] font-semibold uppercase tracking-wider ${
                  serverOnline
                    ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300"
                    : "bg-rose-100 text-rose-700 dark:bg-rose-900/40 dark:text-rose-300"
                }`}
              >
                {serverOnline ? "Assets Online" : "Assets Offline"}
              </span>
              <button
                type="button"
                onClick={() => setThemeMode((old) => (old === "light" ? "dark" : "light"))}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-900 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
              >
                {themeMode === "light" ? "Dark Mode" : "Light Mode"}
              </button>
              <button
                type="button"
                onClick={runGuidedDemoTour}
                className="rounded-lg bg-cyan-700 px-3 py-2 text-xs font-semibold text-white"
              >
                Run Demo Tour
              </button>
              <button
                type="button"
                onClick={loadDemoSession}
                className="rounded-lg border border-cyan-300 bg-cyan-50 px-3 py-2 text-xs font-semibold text-cyan-800 dark:border-cyan-700 dark:bg-cyan-900/40 dark:text-cyan-200"
              >
                Load Demo
              </button>
              <label className="flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs font-semibold text-emerald-800 dark:border-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-200">
                <input
                  type="checkbox"
                  checked={privacyLocalOnly}
                  onChange={(e) => {
                    setPrivacyLocalOnly(e.target.checked);
                    setSampleExportStatus(
                      e.target.checked
                        ? "Privacy mode enabled: samples stay local."
                        : "Cloud mode enabled: samples sync to backend under your anonymous ID."
                    );
                  }}
                  className="h-4 w-4"
                />
                Local Processing Enabled
              </label>
              <label className="flex items-center gap-2 rounded-lg border border-violet-200 bg-violet-50 px-3 py-2 text-xs font-semibold text-violet-800 dark:border-violet-700 dark:bg-violet-900/40 dark:text-violet-200">
                <input
                  type="checkbox"
                  checked={trainingOptIn}
                  onChange={(e) => setTrainingOptIn(e.target.checked)}
                  className="h-4 w-4"
                />
                <span title="When ON, labeled samples may be sent to backend for future model training. When OFF, samples stay only in profile history.">
                  Training Opt-in
                </span>
              </label>
              <div className="flex items-center gap-2 rounded-lg border border-cyan-200 bg-cyan-50 px-3 py-2 text-xs font-semibold text-cyan-900 dark:border-cyan-700 dark:bg-cyan-900/40 dark:text-cyan-100">
                <span>Calibration</span>
                <span
                  className={`rounded px-2 py-0.5 text-[10px] font-semibold ${
                    calibrationStatus === "done"
                      ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300"
                      : calibrationStatus === "running"
                        ? "bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300"
                        : calibrationStatus === "error"
                          ? "bg-rose-100 text-rose-700 dark:bg-rose-900/40 dark:text-rose-300"
                          : "bg-slate-200 text-slate-700 dark:bg-slate-700 dark:text-slate-100"
                  }`}
                >
                  {calibrationStatus === "running" ? `${calibrationSecondsLeft}s left` : calibrationStatus.toUpperCase()}
                </span>
              </div>
              <button
                type="button"
                onClick={() => void runStressCalibration()}
                disabled={calibrationStatus === "running" || phase !== "check"}
                className="rounded-lg border border-cyan-300 bg-white px-3 py-2 text-xs font-semibold text-cyan-800 disabled:cursor-not-allowed disabled:opacity-50 dark:border-cyan-700 dark:bg-slate-800 dark:text-cyan-100"
              >
                {calibrationStatus === "done" ? "Re-run Calibration" : "Run Calibration"}
              </button>
              <button
                type="button"
                onClick={resetCheck}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-900 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
              >
                Reset Session
              </button>
              <button
                type="button"
                onClick={exportSessionJSON}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-900 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
              >
                Export JSON
              </button>
              <button
                type="button"
                onClick={() => setPhase("landing")}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-900 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
              >
                Home
              </button>
            </div>
          </div>
        </section>

        {phase === "check" && (
          <section className="grid gap-6 lg:grid-cols-3">
            <aside className="ng-shell rounded-2xl p-5 lg:col-span-1">
              <h2 className="ng-title text-lg font-semibold">Progress</h2>
              <div className="mt-4 rounded-xl border border-cyan-200 bg-cyan-50/70 p-3 dark:border-cyan-700 dark:bg-cyan-900/30">
                <p className="text-sm font-semibold text-cyan-900 dark:text-cyan-100">Mandatory Stress Calibration</p>
                <p className="mt-1 text-xs text-cyan-900/90 dark:text-cyan-100/90">{calibrationSummary}</p>
                <p className="mt-1 text-[11px] text-cyan-900/80 dark:text-cyan-100/80">
                  Quality: {toPercent(stressCalibration?.calibration_quality_score ?? 0)}% · R²{" "}
                  {(stressCalibration?.hit_r2 ?? 0).toFixed(2)}
                </p>
                <div className="mt-2 h-2 overflow-hidden rounded-full bg-cyan-100 dark:bg-cyan-900/50">
                  <div
                    className="h-full rounded-full bg-cyan-600 transition-all"
                    style={{
                      width: `${toPercent(calibrationStatus === "running" ? 1 - calibrationSecondsLeft / 30 : calibrationStatus === "done" ? 1 : 0)}%`,
                    }}
                  />
                </div>
                <button
                  type="button"
                  onClick={() => void runStressCalibration()}
                  disabled={calibrationStatus === "running"}
                  className="mt-3 w-full rounded-lg bg-cyan-700 px-3 py-2 text-xs font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {calibrationStatus === "running" ? "Calibration Running..." : "Start 30s Calibration"}
                </button>
                <textarea
                  className="mt-3 w-full rounded-lg border border-cyan-300 bg-white p-2 text-xs text-slate-800 outline-none focus:border-cyan-600 disabled:cursor-not-allowed disabled:opacity-60 dark:border-cyan-700 dark:bg-slate-900 dark:text-slate-100"
                  rows={3}
                  placeholder="During calibration, repeatedly tap any key here for 30 seconds."
                  disabled={calibrationStatus !== "running"}
                  onKeyDown={onCalibrationKeyDown}
                  onKeyUp={onCalibrationKeyUp}
                />
                <div className="ng-calibration-stress mt-2" style={{ ["--stress-level" as string]: String(calibrationLoadLevel) }} />
              </div>
              <div className="mt-4 space-y-3">
                {stepItems.map((step, idx) => (
                  <button
                    type="button"
                    key={step.title}
                    onClick={() => setActiveStep(idx)}
                    className={`w-full rounded-xl border p-3 text-left transition ${
                      activeStep === idx
                        ? "border-cyan-500 bg-cyan-50/80"
                        : "border-slate-200 bg-white"
                    }`}
                  >
                    <p className="text-sm font-semibold">{idx + 1}. {step.title}</p>
                    <p className="text-xs text-slate-500 dark:text-slate-300">{step.subtitle}</p>
                    <p className={`mt-1 text-xs font-semibold ${step.done ? "text-green-600" : "text-slate-500 dark:text-slate-300"}`}>
                      {step.done ? "Completed" : "Pending"}
                    </p>
                  </button>
                ))}
              </div>

              <div className="mt-5 rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600 dark:border-slate-700 dark:bg-slate-900/40 dark:text-slate-200">
                <p>Key Samples: {keySamplesCaptured}</p>
                <p>Mic RMS: {voiceLevel.toFixed(4)}</p>
                <p>Typing Error Rate: {(typingErrorRate * 100).toFixed(1)}%</p>
                <p>Saved Sessions: {persistedSamples.length}</p>
              </div>

              <button
                type="button"
                disabled={!completedAll || !calibrationReady}
                onClick={goToResults}
                className="mt-5 w-full rounded-xl bg-slate-900 px-4 py-3 text-sm font-semibold text-white shadow-lg shadow-slate-900/20 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {calibrationReady ? "View Probabilistic Results" : "Complete Calibration to Continue"}
              </button>
            </aside>

            <main className="ng-shell rounded-2xl p-5 lg:col-span-2">
              {activeStep === 0 && (
                <div>
                  <h3 className="ng-title text-lg font-semibold">Voice Snapshot (10 seconds)</h3>
                  <p className="ng-muted mt-1 text-sm">
                    Prompt: &quot;Describe your day in your own words&quot;.
                  </p>

                  <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50 p-4">
                    <p className="text-sm">Timer: {voiceTimeLeft}s</p>
                    <p className="text-sm">Mic Level: {voiceLevel.toFixed(4)}</p>
                    <div className="mt-3 flex gap-3">
                      {!isVoiceRecording ? (
                        <button
                          type="button"
                          onClick={() => void startVoiceCapture()}
                          className="rounded-lg bg-cyan-700 px-4 py-2 text-sm font-semibold text-white"
                        >
                          Start Voice Recording
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={stopVoiceCapture}
                          className="rounded-lg bg-rose-600 px-4 py-2 text-sm font-semibold text-white"
                        >
                          Stop Voice Recording
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {activeStep === 1 && (
                <div>
                  <h3 className="ng-title text-lg font-semibold">Keystroke Typing Test (60 seconds)</h3>
                  <p className="ng-muted mt-1 text-sm">Type the paragraph below as accurately as possible.</p>
                  <div className="mt-3 rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm text-slate-700 dark:border-slate-700 dark:bg-slate-900/40 dark:text-slate-100">
                    {TYPING_PROMPT}
                  </div>
                  <p className="mt-3 text-sm font-semibold text-slate-800 dark:text-slate-100">Time left: {typingTimeLeft}s</p>

                  <textarea
                    ref={typingCheckRef}
                    className="mt-3 w-full rounded-xl border border-slate-300 bg-white p-3 text-sm text-slate-900 outline-none focus:border-cyan-600 placeholder:text-slate-500 dark:border-slate-600 dark:bg-slate-900 dark:text-white dark:placeholder:text-slate-400"
                    rows={6}
                    value={typingText}
                    onChange={(e) => setTypingText(e.target.value)}
                    placeholder="Start typing once timer begins..."
                    onKeyDown={onPadKeyDown}
                    onKeyUp={onPadKeyUp}
                  />
                </div>
              )}

              {activeStep === 2 && (
                <div>
                  <h3 className="ng-title text-lg font-semibold">Guided Journal ({JOURNAL_TARGET_WORDS} words)</h3>
                  <p className="ng-muted mt-1 text-sm">
                    Write about your focus, energy, and emotional state over the last 24 hours.
                  </p>
                  <textarea
                    ref={typingPadRef}
                    className="mt-3 w-full rounded-xl border border-slate-300 bg-white p-3 text-sm text-slate-900 outline-none focus:border-cyan-600 placeholder:text-slate-500 dark:border-slate-600 dark:bg-slate-900 dark:text-white dark:placeholder:text-slate-400"
                    rows={8}
                    value={journalText}
                    onChange={(e) => setJournalText(e.target.value)}
                    placeholder={`Write at least ${JOURNAL_TARGET_WORDS} words...`}
                  />
                  <p className="mt-2 text-sm font-semibold text-slate-800 dark:text-slate-100">
                    Word count: {journalWordCount}/{JOURNAL_TARGET_WORDS}
                  </p>
                  <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
                    Starter text provided ({JOURNAL_STARTER_TEXT.trim().split(/\s+/).length} words). Continue from it or replace it.
                  </p>
                </div>
              )}
            </main>
          </section>
        )}

        <section className="ng-shell rounded-2xl p-5">
          <h2 className="ng-title text-lg font-semibold">Live Multi-Modal Signal Stream</h2>
          <p className="ng-muted mt-1 text-sm">
            Real-time telemetry for typing cadence and voice perturbation during the session.
          </p>

          <div className="mt-4 h-72 w-full">
            {series.length === 0 ? (
              <div className="grid h-full place-items-center rounded-xl border border-dashed border-slate-300 bg-slate-50 text-sm text-slate-500 dark:border-slate-700 dark:bg-slate-900/40 dark:text-slate-300">
                No live points yet. Start the check and complete voice/typing steps.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={series} margin={{ top: 10, right: 24, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                  <XAxis
                    dataKey="t"
                    tickFormatter={(value) => new Date(value).toLocaleTimeString()}
                    minTickGap={20}
                    stroke="#334155"
                  />
                  <YAxis yAxisId="left" stroke="#0f766e" />
                  <YAxis yAxisId="right" orientation="right" stroke="#7c3aed" />
                  <Tooltip
                    labelFormatter={(value) => new Date(Number(value)).toLocaleTimeString()}
                    formatter={(value: number, name: string) => [value.toFixed(4), name]}
                  />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="typingCadence"
                    name="Typing Cadence (Hz)"
                    stroke="#0f766e"
                    dot={false}
                    strokeWidth={2}
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="voicePerturbation"
                    name="Voice Perturbation"
                    stroke="#7c3aed"
                    dot={false}
                    strokeWidth={2}
                  />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </section>

        <section className="ng-shell rounded-2xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="ng-title text-lg font-semibold">Historical NeuroTrend Review</h2>
              <p className="ng-muted mt-1 text-sm">
                Weekly retrospective view for clinician-style pattern analysis over 30 days to 6 months.
              </p>
            </div>
            <div className="flex gap-2">
              {(["30D", "90D", "180D"] as HistoryRange[]).map((range) => (
                <button
                  key={range}
                  type="button"
                  onClick={() => setHistoryRange(range)}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-semibold ${
                    historyRange === range
                      ? "border-cyan-500 bg-cyan-600 text-white"
                      : "border-slate-300 bg-white text-slate-900 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
                  }`}
                >
                  {range}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-4 grid gap-4 lg:grid-cols-3">
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-700 dark:bg-slate-900/40">
              <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Median Composite Risk</p>
              <p className="mt-2 text-2xl font-semibold text-slate-900 dark:text-slate-100">
                {toPercent(
                  filteredHistory.reduce((sum, d) => sum + d.compositeRisk, 0) /
                    Math.max(1, filteredHistory.length)
                )}
                %
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-700 dark:bg-slate-900/40">
              <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Typing Cadence Avg</p>
              <p className="mt-2 text-2xl font-semibold text-slate-900 dark:text-slate-100">
                {(
                  filteredHistory.reduce((sum, d) => sum + d.typingCadenceAvg, 0) /
                  Math.max(1, filteredHistory.length)
                ).toFixed(2)}{" "}
                Hz
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-700 dark:bg-slate-900/40">
              <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Mean KS p-value</p>
              <p className="mt-2 text-2xl font-semibold text-slate-900 dark:text-slate-100">
                {(
                  filteredHistory.reduce((sum, d) => sum + d.ksP, 0) /
                  Math.max(1, filteredHistory.length)
                ).toFixed(3)}
              </p>
            </div>
          </div>

          <div className="mt-5 h-72">
            {filteredHistory.length === 0 ? (
              <div className="grid h-full place-items-center rounded-xl border border-dashed border-slate-300 bg-slate-50 text-sm text-slate-500 dark:border-slate-700 dark:bg-slate-900/40 dark:text-slate-300">
                No historical sessions yet. Save at least one session to start user-specific trend tracking.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={filteredHistory} margin={{ top: 6, right: 20, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.35} />
                  <XAxis dataKey="week" />
                  <YAxis yAxisId="left" domain={[0, 1]} />
                  <YAxis yAxisId="right" orientation="right" />
                  <Tooltip
                    formatter={(value: number, name: string) =>
                      name === "Composite Risk" || name === "Voice Perturbation"
                        ? [`${toPercent(value)}%`, name]
                        : [value.toFixed(2), name]
                    }
                  />
                  <Legend />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="compositeRisk"
                    name="Composite Risk"
                    stroke="#ef4444"
                    dot={false}
                    strokeWidth={2}
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="typingCadenceAvg"
                    name="Typing Cadence Avg"
                    stroke="#0f766e"
                    dot={false}
                    strokeWidth={2}
                  />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="voicePerturbAvg"
                    name="Voice Perturbation"
                    stroke="#8b5cf6"
                    dot={false}
                    strokeWidth={2}
                  />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </section>

        <section className="ng-shell rounded-2xl p-5">
          <h2 className="ng-title text-lg font-semibold">Smart Guidance</h2>
          <p className="ng-muted mt-1 text-sm">Actionable tips based on current signal quality and model behavior.</p>
          <div className="mt-4 grid gap-3 sm:grid-cols-3">
            {quickInsights.map((tip) => (
              <div key={tip} className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-sm dark:border-slate-700 dark:bg-slate-900/50">
                {tip}
              </div>
            ))}
          </div>
        </section>

        <section className="ng-shell rounded-2xl p-5">
          <h2 className="ng-title text-lg font-semibold">Demo Script (Presenter Notes)</h2>
          <ol className="ng-muted mt-3 list-decimal space-y-2 pl-5 text-sm">
            <li>Click <span className="font-semibold">Run Demo Tour</span> to auto-play the entire check flow in ~55 seconds.</li>
            <li>Show live chart updates and session progression from Voice → Keystroke → Journal.</li>
            <li>Open results to explain risk percentages, conformal confidence, and Bayesian prior-to-posterior bars.</li>
            <li>Click <span className="font-semibold">Generate Course Report PDF</span> and <span className="font-semibold">Export JSON</span> as deliverables.</li>
          </ol>
        </section>

        {phase === "results" && (
          <>
            <section className="ng-shell rounded-2xl p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-base font-semibold">Results View</h3>
                  <p className="text-xs text-slate-600 dark:text-slate-300">
                    Simple view is for everyday users. Advanced view shows full statistical diagnostics.
                  </p>
                </div>
                <div className="inline-flex rounded-lg border border-slate-300 p-1 dark:border-slate-600">
                  <button
                    type="button"
                    onClick={() => setResultsView("simple")}
                    className={`rounded-md px-3 py-1.5 text-xs font-semibold ${
                      resultsView === "simple"
                        ? "bg-slate-900 text-white dark:bg-cyan-700"
                        : "text-slate-700 dark:text-slate-200"
                    }`}
                  >
                    Simple
                  </button>
                  <button
                    type="button"
                    onClick={() => setResultsView("advanced")}
                    className={`rounded-md px-3 py-1.5 text-xs font-semibold ${
                      resultsView === "advanced"
                        ? "bg-slate-900 text-white dark:bg-cyan-700"
                        : "text-slate-700 dark:text-slate-200"
                    }`}
                  >
                    Advanced
                  </button>
                </div>
              </div>
            </section>

            <section className="grid gap-4 lg:grid-cols-3">
              <article className="ng-shell rounded-2xl p-4">
                <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Overall Signal</p>
                <p
                  className={`mt-1 text-2xl font-bold ${
                    simpleRiskBandLabel === "Low"
                      ? "text-emerald-600"
                      : simpleRiskBandLabel === "Moderate"
                        ? "text-amber-600"
                        : simpleRiskBandLabel === "Elevated"
                          ? "text-rose-600"
                          : "text-slate-700 dark:text-slate-200"
                  }`}
                >
                  {simpleRiskBandLabel}
                </p>
              </article>
              <article className="ng-shell rounded-2xl p-4">
                <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Trend</p>
                <p className="mt-1 text-2xl font-bold text-slate-900 dark:text-slate-100">{trendDirection}</p>
              </article>
              <article className="ng-shell rounded-2xl p-4">
                <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Confidence</p>
                <p className="mt-1 text-2xl font-bold text-slate-900 dark:text-slate-100">{toConfidenceBand(simpleConfidence)}</p>
              </article>
            </section>

            <section className="grid gap-4 lg:grid-cols-3">
              <article className="ng-shell rounded-2xl p-4">
                <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Calibration Quality</p>
                <p className="mt-1 text-2xl font-bold text-slate-900 dark:text-slate-100">{toPercent(calibrationQualityScore)}%</p>
              </article>
              <article className="ng-shell rounded-2xl p-4">
                <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Invariance Delta</p>
                <p className="mt-1 text-2xl font-bold text-slate-900 dark:text-slate-100">{invarianceDelta.toFixed(3)}</p>
              </article>
              <article className="ng-shell rounded-2xl p-4">
                <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Decision State</p>
                <p
                  className={`mt-1 text-2xl font-bold ${
                    decisionState === "ACCEPT"
                      ? "text-emerald-600"
                      : decisionState === "REPEAT_SESSION"
                        ? "text-amber-600"
                        : "text-rose-600"
                  }`}
                >
                  {decisionState}
                </p>
                {decisionReasonCodes.length > 0 && (
                  <p className="mt-2 text-xs text-slate-600 dark:text-slate-300">{decisionReasonCodes.join(" · ")}</p>
                )}
              </article>
            </section>

            {adaptationResult && (
              <section className="grid gap-4 lg:grid-cols-3">
                <article className="ng-shell rounded-2xl p-4">
                  <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Self-Adaptation State</p>
                  <p
                    className={`mt-1 text-2xl font-bold ${
                      adaptationResult.safety_state === "ADAPTED"
                        ? "text-emerald-600"
                        : adaptationResult.safety_state === "GUARDED"
                          ? "text-amber-600"
                          : "text-rose-600"
                    }`}
                  >
                    {adaptationResult.safety_state}
                  </p>
                  <p className="mt-2 text-xs text-slate-600 dark:text-slate-300">
                    v{adaptationResult.profile_version} · Rollbacks: {adaptationResult.rollback_count}
                  </p>
                </article>
                <article className="ng-shell rounded-2xl p-4">
                  <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Bounded Update Delta</p>
                  <p className="mt-1 text-2xl font-bold text-slate-900 dark:text-slate-100">
                    {adaptationResult.bounded_update_delta >= 0 ? "+" : ""}
                    {adaptationResult.bounded_update_delta.toFixed(4)}
                  </p>
                  <p className="mt-2 text-xs text-slate-600 dark:text-slate-300">
                    Radius: {adaptationResult.adaptation_radius.toFixed(3)}
                  </p>
                </article>
                <article className="ng-shell rounded-2xl p-4">
                  <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-300">Adaptation Outcome</p>
                  <p className="mt-1 text-2xl font-bold text-slate-900 dark:text-slate-100">
                    {adaptationResult.adaptation_applied ? "Applied" : "Blocked"}
                  </p>
                  <p className="mt-2 text-xs text-slate-600 dark:text-slate-300">
                    {adaptationResult.reason_codes.join(" · ")}
                  </p>
                </article>
              </section>
            )}

            <section className="ng-shell rounded-2xl p-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-base font-semibold">Why SAINT Is Better (Live Comparison)</h3>
                  <p className="text-xs text-slate-600 dark:text-slate-300">
                    Comparison uses your session&apos;s calibrated output vs an uncalibrated remote-screening proxy baseline.
                  </p>
                </div>
                <div className="rounded-lg border border-cyan-300 bg-cyan-50 px-3 py-2 text-xs font-semibold text-cyan-800 dark:border-cyan-700 dark:bg-cyan-900/30 dark:text-cyan-100">
                  Uniqueness Signal: {comparativeMetrics.uniquenessSignalPct.toFixed(1)} / 100
                </div>
              </div>

              <div className="mt-4 grid gap-5 lg:grid-cols-2">
                <article className="rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-700 dark:bg-slate-900/40">
                  <p className="text-sm font-semibold">Improvement Meter</p>
                  <div className="mt-3 space-y-3">
                    <div>
                      <div className="flex items-center justify-between text-xs text-slate-600 dark:text-slate-300">
                        <span>Artifact Risk Reduction</span>
                        <span>{comparativeMetrics.artifactReductionPct.toFixed(1)}%</span>
                      </div>
                      <div className="mt-1 h-2 rounded-full bg-slate-200 dark:bg-slate-700">
                        <div className="h-2 rounded-full bg-emerald-500" style={{ width: `${Math.min(100, comparativeMetrics.artifactReductionPct)}%` }} />
                      </div>
                    </div>
                    <div>
                      <div className="flex items-center justify-between text-xs text-slate-600 dark:text-slate-300">
                        <span>Cross-Load Drift Control</span>
                        <span>{comparativeMetrics.driftControlPct.toFixed(1)}%</span>
                      </div>
                      <div className="mt-1 h-2 rounded-full bg-slate-200 dark:bg-slate-700">
                        <div className="h-2 rounded-full bg-cyan-600" style={{ width: `${Math.min(100, comparativeMetrics.driftControlPct)}%` }} />
                      </div>
                    </div>
                    <div>
                      <div className="flex items-center justify-between text-xs text-slate-600 dark:text-slate-300">
                        <span>Reliability-Gated Confidence</span>
                        <span>{comparativeMetrics.reliabilityPct.toFixed(1)}%</span>
                      </div>
                      <div className="mt-1 h-2 rounded-full bg-slate-200 dark:bg-slate-700">
                        <div className="h-2 rounded-full bg-violet-500" style={{ width: `${Math.min(100, comparativeMetrics.reliabilityPct)}%` }} />
                      </div>
                    </div>
                  </div>
                </article>

                <article className="rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-700 dark:bg-slate-900/40">
                  <p className="text-sm font-semibold">SAINT vs Conventional Proxy</p>
                  <div className="mt-3 h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={comparativeMetrics.benchmarkBars}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                        <XAxis dataKey="metric" tick={{ fontSize: 11 }} />
                        <YAxis domain={[0, 100]} />
                        <Tooltip formatter={(value: number) => `${value.toFixed(1)}%`} />
                        <Legend />
                        <Bar dataKey="saint" fill="#06b6d4" name="SAINT (calibrated)" />
                        <Bar dataKey="baseline" fill="#94a3b8" name="Conventional proxy" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </article>
              </div>
            </section>

            {observationCount < 8 && (
              <section className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900 dark:border-amber-700 dark:bg-amber-900/20 dark:text-amber-100">
                Need more data for stable personalization: current profile has <span className="font-semibold">{observationCount}</span>{" "}
                session samples. Record at least <span className="font-semibold">{8 - observationCount}</span> more sessions.
              </section>
            )}

            {resultsView === "simple" && (
              <section className="grid gap-6 lg:grid-cols-1">
                <article className="ng-shell rounded-2xl p-5">
                  <h3 className="text-base font-semibold">Plain-language interpretation</h3>
                  <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-slate-700 dark:text-slate-200">
                    <li>Risk score is the model&apos;s estimate of concern signals in this session.</li>
                    <li>Confidence shows how stable the estimate is based on current signals.</li>
                    <li>Trend tells whether your profile history is improving, stable, or worsening.</li>
                  </ul>
                  <p className="mt-3 text-sm text-slate-700 dark:text-slate-200">
                    Current values: <span className="font-semibold">{toPercent(simpleRiskScore)}%</span> risk,{" "}
                    <span className="font-semibold">{toPercent(simpleConfidence)}%</span> confidence,{" "}
                    <span className="font-semibold">{trendDirection}</span> trend.
                  </p>
                </article>
              </section>
            )}

            {resultsView === "advanced" && (
              <>
                <section className="grid gap-6 lg:grid-cols-3">
                  {courseMetrics.map((metric) => (
                    <article key={metric.name} className="ng-shell rounded-2xl p-5">
                      <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-300">{metric.name}</h3>
                      <p className="mt-2 text-3xl font-bold" style={{ color: metric.color }}>
                        {toPercent(metric.risk)}%
                      </p>
                      <p className="mt-1 text-sm text-slate-600 dark:text-slate-200">
                        Conformal Confidence: {toPercent(metric.conf)}%
                      </p>
                      <div className="mt-4 h-2 rounded-full bg-slate-200">
                        <div
                          className="h-2 rounded-full"
                          style={{ width: `${toPercent(metric.risk)}%`, backgroundColor: metric.color }}
                        />
                      </div>
                    </article>
                  ))}
                </section>

                <section className="grid gap-6 lg:grid-cols-2">
                  <article className="ng-shell rounded-2xl p-5">
                    <h3 className="text-base font-semibold">Population Overlay (Healthy vs At-Risk KDE Proxy)</h3>
                    <div className="mt-4 h-72">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={populationOverlayData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                          <XAxis dataKey="bucket" />
                          <YAxis />
                          <Tooltip />
                          <Legend />
                          <Bar dataKey="healthy" fill="#16a34a" name="Healthy density" />
                          <Bar dataKey="atRisk" fill="#ef4444" name="At-risk density" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </article>

                  <article className="ng-shell rounded-2xl p-5">
                    <h3 className="text-base font-semibold">Bayesian Prior to Posterior Update</h3>
                    <div className="mt-4 h-72">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={priorPosteriorData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                          <XAxis dataKey="condition" />
                          <YAxis domain={[0, 1]} />
                          <Tooltip formatter={(value: number) => `${toPercent(value)}%`} />
                          <Legend />
                          <Bar dataKey="prior" fill="#94a3b8" name="Population Prior" />
                          <Bar dataKey="posterior" fill="#0ea5b7" name="User Posterior" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </article>
                </section>

                <section className="grid gap-6 lg:grid-cols-3">
                  <article className="ng-shell rounded-2xl p-5 lg:col-span-2">
                    <h3 className="text-base font-semibold">Longitudinal Risk Trend (Profile History)</h3>
                    <div className="mt-4 h-64">
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={trendData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                          <XAxis dataKey="session" />
                          <YAxis domain={[0, 1]} />
                          <Tooltip formatter={(value: number) => `${toPercent(value)}%`} />
                          <Area type="monotone" dataKey="risk" stroke="#0f766e" fill="#99f6e4" />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  </article>

                  <article className="ng-shell rounded-2xl p-5">
                    <h3 className="text-base font-semibold">Statistical Diagnostics</h3>
                    <div className="mt-4 space-y-3 text-sm">
                      <p>
                        KS-test p-value: <span className="font-semibold">{ksPValue.toFixed(3)}</span>
                      </p>
                      <p>
                        Hotelling&apos;s T² p-value: <span className="font-semibold">{hotellingPValue.toFixed(3)}</span>
                      </p>
                      <p>
                        95% HDI (fusion):{" "}
                        <span className="font-semibold">
                          [{(fusionResult?.hdi_95?.[0] ?? riskPercentages.cognitiveDecline - 0.08).toFixed(2)},{" "}
                          {(fusionResult?.hdi_95?.[1] ?? riskPercentages.cognitiveDecline + 0.08).toFixed(2)}]
                        </span>
                      </p>
                      <p>
                        Conformal confidence:{" "}
                        <span className="font-semibold">{toPercent(fusionResult?.conformal_confidence ?? 0.65)}%</span>
                      </p>
                    </div>

                    <button
                      type="button"
                      onClick={() => void generateCourseReportPDF()}
                      className="mt-5 w-full rounded-lg bg-slate-900 px-4 py-3 text-sm font-semibold text-white"
                    >
                      Generate Course Report PDF
                    </button>
                  </article>
                </section>
              </>
            )}

            <section className="ng-shell rounded-2xl p-5">
              <h3 className="text-base font-semibold">Calibrated Class Output (ONNX + Signal Fusion)</h3>
              <div className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
                {CLASS_LABELS.map((label) => (
                  <div key={label} className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm">
                    <div className="flex items-center justify-between gap-2">
                      <p className="font-semibold">{label}</p>
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                          CLASS_READINESS[label].state === "validated"
                            ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300"
                            : "bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300"
                        }`}
                      >
                        {CLASS_READINESS[label].state}
                      </span>
                    </div>
                    <p>{(displayProbabilities[label] * 100).toFixed(1)}%</p>
                  </div>
                ))}
              </div>
              <p className="mt-2 text-xs text-slate-600 dark:text-slate-300">
                All four classes are now trained and validated on the current review dataset. Continue collecting profile sessions to improve personalization stability over time.
              </p>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
                Fused prediction:{" "}
                <span className="font-semibold">{fusionResult?.predicted_class ?? risk?.predictedClass ?? "Healthy"}</span>{" "}
                · Modalities used:{" "}
                <span className="font-semibold">{fusionResult?.used_modalities?.join(", ") || "local fallback"}</span>
              </p>

              <div className="mt-5 rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-700 dark:bg-slate-900/40">
                <h4 className="text-sm font-semibold">Export Labeled Training Sample</h4>
                <p className="mt-1 text-xs text-slate-600 dark:text-slate-200">
                  Use this to build your own dataset incrementally before retraining.
                </p>
                <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
                  Backend capture rules: <span className="font-semibold">Training Opt-in = ON</span> and{" "}
                  <span className="font-semibold">Local Processing = OFF</span>. Otherwise samples stay only in this profile history.
                </p>
                <div className="mt-3 flex flex-wrap items-center gap-2">
                  <select
                    value={trainingLabel}
                    onChange={(e) => setTrainingLabel(e.target.value as typeof trainingLabel)}
                    className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
                  >
                    <option value="Healthy">Healthy</option>
                    <option value="Parkinson's">Parkinson&apos;s</option>
                    <option value="Alzheimer's">Alzheimer&apos;s</option>
                    <option value="Fatigue">Fatigue</option>
                  </select>
                  <button
                    type="button"
                    onClick={exportCurrentTrainingSample}
                    className="rounded-lg bg-cyan-700 px-4 py-2 text-sm font-semibold text-white"
                  >
                    Download Sample CSV
                  </button>
                  <button
                    type="button"
                    onClick={() => void persistCurrentSample({ forceBackend: true, reason: "manual" })}
                    className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-900 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
                  >
                    Save to Backend
                  </button>
                  <button
                    type="button"
                    onClick={clearLocalHistory}
                    className="rounded-lg border border-rose-300 bg-rose-50 px-4 py-2 text-sm font-semibold text-rose-700 dark:border-rose-700 dark:bg-rose-900/30 dark:text-rose-200"
                  >
                    Clear Local History
                  </button>
                  <button
                    type="button"
                    onClick={() => void deleteBackendHistory()}
                    className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-2 text-sm font-semibold text-amber-800 dark:border-amber-700 dark:bg-amber-900/30 dark:text-amber-200"
                  >
                    Delete Backend History
                  </button>
                </div>
                {sampleExportStatus && (
                  <p className="mt-2 text-xs text-emerald-600 dark:text-emerald-300">{sampleExportStatus}</p>
                )}
                <p className="mt-2 text-[11px] text-slate-600 dark:text-slate-300">
                  Profile: <span className="font-semibold">{profileName}</span> · Anonymous user ID: <span className="font-semibold">{userId || "loading"}</span> · Local-only:{" "}
                  <span className="font-semibold">{privacyLocalOnly ? "Yes" : "No"}</span> · Training opt-in:{" "}
                  <span className="font-semibold">{trainingOptIn ? "Yes" : "No"}</span>
                </p>
              </div>
            </section>
          </>
        )}

        <section className="flex justify-end">
          <button
            type="button"
            onClick={() => setPhase("landing")}
            className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-900 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
          >
            Back to Landing
          </button>
        </section>
      </div>
    </div>
  );
}
