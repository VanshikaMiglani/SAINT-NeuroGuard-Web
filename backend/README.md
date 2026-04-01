# NeuroGuard Backend (Data Collection MVP)

## Run
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Required for production-grade privacy. Use your own strong secrets.
export NEUROGUARD_HASH_SECRET="replace-with-long-random-secret"
# Generate once: python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
export NEUROGUARD_ENCRYPTION_KEY="replace-with-generated-fernet-key"
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Endpoints
- `GET /health`
- `POST /api/v1/samples`
- `GET /api/v1/samples?user_id=...`
- `GET /api/v1/samples/export.csv?user_id=...`
- `DELETE /api/v1/samples?user_id=...`
- `POST /api/v1/calibration/estimate`
- `POST /api/v1/calibration/apply`
- `POST /api/v1/fusion/infer`
- `POST /api/v1/fusion/infer_v2`

## Privacy model
- `user_id` from client is never stored raw.
- Backend stores `HMAC-SHA256(user_id)` (`user_hash`) for partitioning.
- Full feature payload is encrypted at rest with Fernet (AES-CBC + HMAC).
- Export/list decrypts server-side only for matching user hash.

## Sample POST body
```json
{
  "user_id": "ng_abcd1234",
  "label": "Healthy",
  "local_only": false,
  "training_opt_in": false,
  "condition_label": "baseline",
  "run_id": "run_1741291000_a1b2c3",
  "app_version": "trl4-v1",
  "hold_time_ms": 80.0,
  "flight_time_ms": 105.0,
  "jitter": 0.12,
  "shimmer": 0.08,
  "event_loop_lag_ms": 12.4,
  "audio_callback_jitter_ms": 4.2,
  "frame_drop_rate": 0.08,
  "device_tier_score": 0.74,
  "ambient_noise_snr_db": 17.5,
  "mfcc_1": 0.0,
  "mfcc_2": 0.0,
  "mfcc_3": 0.0,
  "mfcc_4": 0.0,
  "mfcc_5": 0.0,
  "mfcc_6": 0.0,
  "mfcc_7": 0.0,
  "mfcc_8": 0.0,
  "mfcc_9": 0.0,
  "mfcc_10": 0.0,
  "mfcc_11": 0.0,
  "mfcc_12": 0.0,
  "mfcc_13": 0.0,
  "raw_risk_score": 0.58,
  "corrected_risk_score": 0.49,
  "reliability_score": 0.72,
  "residual_bias_index": 0.18,
  "low_confidence_reason_codes": "HIGH_EVENT_LOOP_LAG|LOW_AUDIO_SNR"
}
```

CSV export from `/api/v1/samples/export.csv` is directly compatible with `scripts/train_model.py --combined_csv`.

## Fusion inference example
```bash
curl -X POST http://127.0.0.1:8000/api/v1/fusion/infer \
  -H "Content-Type: application/json" \
  -d '{
    "keystroke_probs": {"Healthy": 0.72, "Parkinson'"'"'s": 0.18, "Alzheimer'"'"'s": 0.05, "Fatigue": 0.05},
    "voice_probs": {"Healthy": 0.61, "Parkinson'"'"'s": 0.24, "Alzheimer'"'"'s": 0.06, "Fatigue": 0.09},
    "text_probs": {"Healthy": 0.48, "Parkinson'"'"'s": 0.06, "Alzheimer'"'"'s": 0.18, "Fatigue": 0.28}
  }'
```

Response includes:
- `fused_probabilities` (4-class normalized output)
- `predicted_class`
- `risk_score` (`1 - P(Healthy)`)
- `conformal_confidence` (entropy-based confidence proxy)
- `hdi_95` (probability interval proxy)

## Calibrated fusion (`infer_v2`) example
```bash
curl -X POST http://127.0.0.1:8000/api/v1/fusion/infer_v2 \
  -H "Content-Type: application/json" \
  -d '{
    "keystroke_probs": {"Healthy": 0.72, "Parkinson'"'"'s": 0.18, "Alzheimer'"'"'s": 0.05, "Fatigue": 0.05},
    "voice_probs": {"Healthy": 0.61, "Parkinson'"'"'s": 0.24, "Alzheimer'"'"'s": 0.06, "Fatigue": 0.09},
    "text_probs": {"Healthy": 0.48, "Parkinson'"'"'s": 0.06, "Alzheimer'"'"'s": 0.18, "Fatigue": 0.28},
    "event_loop_lag_ms": 12.4,
    "audio_callback_jitter_ms": 4.2,
    "frame_drop_rate": 0.08,
    "device_tier_score": 0.74,
    "ambient_noise_snr_db": 17.5
  }'
```

Response adds:
- `raw_risk_score` and `corrected_risk_score`
- `reliability_score`
- `residual_bias_index`
- `low_confidence_reason_codes`
- `confound_vector`
