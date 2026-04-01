from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


class SessionSample(Base):
    # Secure table format: hashed user identity + encrypted payload blob.
    __tablename__ = "session_samples_secure_v1"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_hash: Mapped[str] = mapped_column(String(64), index=True)
    encrypted_payload: Mapped[str] = mapped_column(Text)
    local_only: Mapped[int] = mapped_column(Integer, default=1, index=True)
    training_opt_in: Mapped[int] = mapped_column(Integer, default=0, index=True)

    captured_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)
