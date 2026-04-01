from __future__ import annotations

import base64
import hashlib
import hmac
import os
from functools import lru_cache

from cryptography.fernet import Fernet


DEFAULT_HASH_SECRET = "neuroguard-dev-hash-secret-change-me"
DEFAULT_ENCRYPTION_SEED = "neuroguard-dev-encryption-seed-change-me"


def _build_fernet_key_from_seed(seed: str) -> bytes:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest)


@lru_cache(maxsize=1)
def get_fernet() -> Fernet:
    # Preferred: explicit 32-byte Fernet key in base64 form.
    explicit_key = os.getenv("NEUROGUARD_ENCRYPTION_KEY", "").strip()
    if explicit_key:
        try:
            return Fernet(explicit_key.encode("utf-8"))
        except Exception:
            # If user exported a placeholder (e.g., "your-key"), keep service alive
            # by falling back to deterministic local seed.
            pass

    # Dev fallback: derive deterministic key from a local seed.
    seed = os.getenv("NEUROGUARD_ENCRYPTION_SEED", DEFAULT_ENCRYPTION_SEED)
    return Fernet(_build_fernet_key_from_seed(seed))


def hash_user_id(user_id: str) -> str:
    secret = os.getenv("NEUROGUARD_HASH_SECRET", DEFAULT_HASH_SECRET).encode("utf-8")
    digest = hmac.new(secret, user_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return digest
