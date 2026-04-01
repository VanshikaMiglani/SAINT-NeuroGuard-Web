export const TRAINING_FEATURE_COLUMNS = [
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
] as const;

export type TrainingFeatureColumn = (typeof TRAINING_FEATURE_COLUMNS)[number];

export type TrainingSampleRow = Record<TrainingFeatureColumn, number> & {
  label: "Healthy" | "Parkinson's" | "Alzheimer's" | "Fatigue";
};
