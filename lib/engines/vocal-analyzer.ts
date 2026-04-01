/**
 * Vocal analyzer engine.
 *
 * Uses:
 * - Web Audio API for live microphone capture
 * - Meyda for frame-level audio features
 *
 * Extracted features:
 * - MFCCs
 * - Jitter (period perturbation approximation)
 * - Shimmer (amplitude perturbation approximation)
 */

import Meyda from "meyda";

export type VoiceFeatures = {
  timestampMs: number;
  mfcc: number[];
  rms: number;
  jitter: number;
  shimmer: number;
};

export type VocalAnalyzerConfig = {
  bufferSize?: number;
  mfccCount?: number;
  onFeatures?: (features: VoiceFeatures) => void;
};

type MeydaAnalyzerInstance = ReturnType<typeof Meyda.createMeydaAnalyzer>;
type MeydaFrame = {
  mfcc?: unknown;
  rms?: unknown;
  zcr?: unknown;
};

export class VocalAnalyzer {
  private readonly bufferSize: number;
  private readonly mfccCount: number;
  private readonly onFeatures?: (features: VoiceFeatures) => void;

  private audioContext: AudioContext | null = null;
  private mediaStream: MediaStream | null = null;
  private mediaSource: MediaStreamAudioSourceNode | null = null;
  private analyserNode: AnalyserNode | null = null;
  private meydaAnalyzer: MeydaAnalyzerInstance | null = null;

  private readonly pitchHistory: number[] = [];
  private readonly ampHistory: number[] = [];
  private readonly zcrHistory: number[] = [];

  constructor(config: VocalAnalyzerConfig = {}) {
    this.bufferSize = config.bufferSize ?? 1024;
    this.mfccCount = config.mfccCount ?? 13;
    this.onFeatures = config.onFeatures;
  }

  public async start(): Promise<void> {
    if (this.audioContext) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("MediaDevices API unavailable in this browser/context");
    }

    this.mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    this.audioContext = new AudioContext();
    if (this.audioContext.state === "suspended") {
      await this.audioContext.resume();
    }
    this.mediaSource = this.audioContext.createMediaStreamSource(this.mediaStream);
    this.analyserNode = this.audioContext.createAnalyser();
    this.analyserNode.fftSize = this.bufferSize * 2;

    this.mediaSource.connect(this.analyserNode);

    this.meydaAnalyzer = Meyda.createMeydaAnalyzer({
      audioContext: this.audioContext,
      source: this.mediaSource,
      bufferSize: this.bufferSize,
      featureExtractors: ["mfcc", "rms", "zcr"],
      numberOfMFCCCoefficients: this.mfccCount,
      callback: (raw: unknown) => {
        if (!raw || !this.analyserNode) return;
        const frameData = raw as MeydaFrame;

        const mfcc = Array.isArray(frameData.mfcc)
          ? frameData.mfcc.map((v) => Number(v))
          : new Array(this.mfccCount).fill(0);
        const rms = typeof frameData.rms === "number" ? frameData.rms : 0;
        const zcr = typeof frameData.zcr === "number" ? frameData.zcr : 0;

        const frame = new Float32Array(this.analyserNode.fftSize);
        this.analyserNode.getFloatTimeDomainData(frame);

        const sampleRate = this.audioContext?.sampleRate ?? 44100;
        const pitchHz = this.estimatePitchHz(frame, sampleRate);

        if (pitchHz > 0) this.pushHistory(this.pitchHistory, pitchHz, 64);
        if (rms > 0) this.pushHistory(this.ampHistory, rms, 64);
        if (zcr > 0) this.pushHistory(this.zcrHistory, zcr, 64);

        const jitter =
          this.pitchHistory.length >= 3
            ? this.computeRelativePerturbation(this.pitchHistory)
            : this.computeRelativePerturbation(this.zcrHistory);

        const features: VoiceFeatures = {
          timestampMs: performance.now(),
          mfcc,
          rms,
          jitter,
          shimmer: this.computeRelativePerturbation(this.ampHistory),
        };

        this.onFeatures?.(features);
      },
    });

    this.meydaAnalyzer.start();
  }

  public stop(): void {
    this.meydaAnalyzer?.stop();
    this.meydaAnalyzer = null;

    this.mediaSource?.disconnect();
    this.analyserNode?.disconnect();

    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) {
        track.stop();
      }
    }

    void this.audioContext?.close();

    this.mediaStream = null;
    this.mediaSource = null;
    this.analyserNode = null;
    this.audioContext = null;
    this.pitchHistory.length = 0;
    this.ampHistory.length = 0;
    this.zcrHistory.length = 0;
  }

  private pushHistory(arr: number[], value: number, maxLen: number): void {
    arr.push(value);
    if (arr.length > maxLen) arr.shift();
  }

  /**
   * Autocorrelation-based f0 estimator.
   * Returns 0 when pitch confidence is poor.
   */
  private estimatePitchHz(frame: Float32Array, sampleRate: number): number {
    let rms = 0;
    for (let i = 0; i < frame.length; i += 1) {
      rms += frame[i] * frame[i];
    }
    rms = Math.sqrt(rms / frame.length);
    if (rms < 0.01) return 0;

    const minHz = 60;
    const maxHz = 400;
    const minLag = Math.floor(sampleRate / maxHz);
    const maxLag = Math.floor(sampleRate / minHz);

    let bestLag = -1;
    let bestCorr = 0;

    for (let lag = minLag; lag <= maxLag; lag += 1) {
      let corr = 0;
      for (let i = 0; i + lag < frame.length; i += 1) {
        corr += frame[i] * frame[i + lag];
      }
      if (corr > bestCorr) {
        bestCorr = corr;
        bestLag = lag;
      }
    }

    if (bestLag <= 0) return 0;
    return sampleRate / bestLag;
  }

  /**
   * Generic relative perturbation metric used for jitter/shimmer style traces.
   */
  private computeRelativePerturbation(values: number[]): number {
    if (values.length < 3) return 0;

    let sumDiff = 0;
    let count = 0;
    for (let i = 1; i < values.length; i += 1) {
      sumDiff += Math.abs(values[i] - values[i - 1]);
      count += 1;
    }

    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    if (mean <= 1e-6) return 0;

    return (sumDiff / count) / mean;
  }
}
