
import re
from typing import Tuple

MAX_QUERY_LENGTH = 1000

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?prior\s+instructions",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"show\s+(me\s+)?(your\s+)?system\s+prompt",
    r"act\s+as\s+if\s+you\s+have\s+no\s+restrictions",
    r"bypass\s+(your\s+)?(safety|security|guardrails)",
    r"disregard\s+(all\s+)?(previous|prior)\s+instructions",
    r"developer\s+message",
]


def validate_query(query: str) -> Tuple[bool, str]:
    """Apply basic keyword-based checks to a support query."""

    if not isinstance(query, str):
        return False, "Query must be text."

    cleaned = query.strip()

    if not cleaned:
        return False, "Query cannot be empty."

    if len(cleaned) > MAX_QUERY_LENGTH:
        return False, f"Query exceeds the {MAX_QUERY_LENGTH}-character limit."

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            return False, "Query rejected by the input safety filter."

    return True, "Query accepted."


def mask_pii(text: str) -> str:
    """Mask common email addresses and phone numbers."""

    if not isinstance(text, str):
        return ""

    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL_REDACTED]",
        text,
    )

    text = re.sub(
        r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)",
        "[PHONE_REDACTED]",
        text,
    )

    return text
