"""Unique, human-readable identifiers (sample IDs, report IDs)."""
from __future__ import annotations

import datetime as dt
import secrets

_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O/1/I ambiguity


def _token(n: int = 4) -> str:
    return "".join(secrets.choice(_ALPHABET) for _ in range(n))


def new_sample_id(now: dt.datetime | None = None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc)
    return f"OI-{now:%Y%m%d}-{_token(4)}"


def new_report_id(now: dt.datetime | None = None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc)
    return f"RPT-{now:%Y%m%d}-{_token(4)}"
