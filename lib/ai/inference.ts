/**
 * Local ONNX inference runner for Neuro-Native.
 *
 * - Tries WebGPU first for low-latency on supported browsers.
 * - Falls back to WASM/CPU when WebGPU is unavailable.
 */

import * as ort from "onnxruntime-web";

export const CLASS_LABELS = ["Healthy", "Parkinson's", "Alzheimer's", "Fatigue"] as const;
export type RiskClass = (typeof CLASS_LABELS)[number];

export type InferenceInput = {
  features: number[];
};

export type InferenceResult = {
  probabilities: Record<RiskClass, number>;
  predictedClass: RiskClass;
  riskScore: number;
  executionProvider: "webgpu" | "wasm";
};

export class NeuroNativeInference {
  private session: ort.InferenceSession | null = null;
  private provider: "webgpu" | "wasm" = "wasm";
  private useMock = false;

  /**
   * Initializes ONNX runtime session.
   * Use `/model.onnx` when the model is served from the Next.js public directory.
   */
  public async init(modelPath = "/model.onnx"): Promise<void> {
    // Next.js dev overlay treats ORT warning logs as console errors; keep logs strict.
    ort.env.logLevel = "error";

    const canUseWebGPU = typeof navigator !== "undefined" && "gpu" in navigator;

    if (canUseWebGPU) {
      try {
        this.session = await ort.InferenceSession.create(modelPath, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
        this.provider = "webgpu";
        return;
      } catch {
        // Fall through to pure WASM.
      }
    }

    try {
      this.session = await ort.InferenceSession.create(modelPath, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      this.provider = "wasm";
    } catch {
      // Keep the UI operational when model asset is missing during local setup.
      this.useMock = true;
      this.session = null;
      this.provider = "wasm";
    }
  }

  public isReady(): boolean {
    return this.session !== null;
  }

  /**
   * Expects the same feature ordering used during model training/export.
   * Input tensor shape: [1, num_tokens].
   */
  public async infer(input: InferenceInput): Promise<InferenceResult> {
    if (this.useMock) {
      return this.mockInfer(input.features);
    }

    if (!this.session) {
      throw new Error("Inference session is not initialized and mock mode is disabled.");
    }

    const tensor = new ort.Tensor("float32", Float32Array.from(input.features), [1, input.features.length]);
    const outputs = await this.session.run({ input: tensor });

    const logits = outputs.logits?.data;
    if (!logits) {
      throw new Error("Model output missing 'logits' tensor.");
    }

    let numericLogits: number[];
    if (logits instanceof Float32Array) {
      numericLogits = Array.from(logits);
    } else if (Array.isArray(logits) && logits.every((v) => typeof v === "number")) {
      numericLogits = logits;
    } else {
      throw new Error("Model output logits must be numeric.");
    }

    const probs = softmax(numericLogits);
    const probabilities = CLASS_LABELS.reduce((acc, label, idx) => {
      acc[label] = probs[idx] ?? 0;
      return acc;
    }, {} as Record<RiskClass, number>);

    const predictedIndex = argMax(probs);
    const predictedClass = CLASS_LABELS[predictedIndex];

    // Risk is interpreted as non-healthy probability mass.
    const riskScore = 1 - probabilities.Healthy;

    return {
      probabilities,
      predictedClass,
      riskScore,
      executionProvider: this.provider,
    };
  }

  private mockInfer(features: number[]): InferenceResult {
    // Minimal heuristic fallback used only when ONNX file is not yet available.
    const hold = Math.max(features[1] ?? 0, 0);
    const flight = Math.max(features[2] ?? 0, 0);
    const jitter = Math.max(features[3] ?? 0, 0);
    const shimmer = Math.max(features[4] ?? 0, 0);

    const stressSignal = sigmoid((hold + flight) / 500);
    const neuroSignal = sigmoid(jitter * 5 + shimmer * 5);

    const healthy = Math.max(0.05, 1 - Math.min(0.9, 0.5 * stressSignal + 0.6 * neuroSignal));
    const parkinson = Math.max(0.02, 0.55 * neuroSignal);
    const alzheimer = Math.max(0.02, 0.25 * neuroSignal + 0.2 * stressSignal);
    const fatigue = Math.max(0.02, 0.6 * stressSignal);

    const raw = [healthy, parkinson, alzheimer, fatigue];
    const probs = softmax(raw);

    const probabilities = CLASS_LABELS.reduce((acc, label, idx) => {
      acc[label] = probs[idx] ?? 0;
      return acc;
    }, {} as Record<RiskClass, number>);

    const predictedClass = CLASS_LABELS[argMax(probs)];
    const riskScore = 1 - probabilities.Healthy;

    return {
      probabilities,
      predictedClass,
      riskScore,
      executionProvider: this.provider,
    };
  }
}

function softmax(values: number[]): number[] {
  const maxVal = Math.max(...values);
  const exps = values.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => (sum === 0 ? 0 : v / sum));
}

function argMax(values: number[]): number {
  let maxIndex = 0;
  for (let i = 1; i < values.length; i += 1) {
    if (values[i] > values[maxIndex]) maxIndex = i;
  }
  return maxIndex;
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}
