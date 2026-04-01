/**
 * Keystroke logger engine.
 *
 * Captures key down/up events and computes:
 * - Hold Time: press -> release duration for same key
 * - Flight Time: previous release -> next press duration
 *
 * All timing values are in milliseconds and sourced from performance.now().
 */

export type KeystrokeSample = {
  key: string;
  pressTimeMs: number;
  releaseTimeMs: number;
  holdTimeMs: number;
  flightTimeMs: number | null;
};

export type KeystrokeLoggerConfig = {
  target?: Document | HTMLElement;
  onSample?: (sample: KeystrokeSample) => void;
};

export class KeystrokeLogger {
  private readonly target: Document | HTMLElement;
  private readonly onSample?: (sample: KeystrokeSample) => void;

  private isRunning = false;
  private activePresses = new Map<string, number>();
  private lastReleaseTimeMs: number | null = null;
  private samples: KeystrokeSample[] = [];

  private readonly keyDownHandler = (event: KeyboardEvent): void => {
    const now = performance.now();

    // Ignore repeat keydown events to avoid unrealistically tiny hold times.
    if (event.repeat) return;

    this.activePresses.set(event.code, now);
  };

  private readonly keyUpHandler = (event: KeyboardEvent): void => {
    const now = performance.now();
    const pressTimeMs = this.activePresses.get(event.code);

    // If we do not have a matching keydown, skip this event.
    if (pressTimeMs === undefined) return;

    const holdTimeMs = now - pressTimeMs;
    const flightTimeMs = this.lastReleaseTimeMs === null ? null : pressTimeMs - this.lastReleaseTimeMs;

    const sample: KeystrokeSample = {
      key: event.code,
      pressTimeMs,
      releaseTimeMs: now,
      holdTimeMs,
      flightTimeMs,
    };

    this.samples.push(sample);
    this.activePresses.delete(event.code);
    this.lastReleaseTimeMs = now;

    this.onSample?.(sample);
  };

  constructor(config: KeystrokeLoggerConfig = {}) {
    this.target = config.target ?? document;
    this.onSample = config.onSample;
  }

  public start(): void {
    if (this.isRunning) return;

    this.target.addEventListener("keydown", this.keyDownHandler as EventListener);
    this.target.addEventListener("keyup", this.keyUpHandler as EventListener);
    this.isRunning = true;
  }

  public stop(): void {
    if (!this.isRunning) return;

    this.target.removeEventListener("keydown", this.keyDownHandler as EventListener);
    this.target.removeEventListener("keyup", this.keyUpHandler as EventListener);
    this.isRunning = false;
  }

  public clear(): void {
    this.activePresses.clear();
    this.lastReleaseTimeMs = null;
    this.samples = [];
  }

  public getSamples(): KeystrokeSample[] {
    return [...this.samples];
  }
}
