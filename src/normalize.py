"""Value normalization shared by agreement checks, rule packs and evaluation.

Kinds: "amount", "quantity", "date", "id", "text", "auto".
"""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Optional

_CURRENCY = re.compile(r"(?i)(₹|rs\.?|inr)")
_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d.%m.%Y",
    "%d %b %Y",
    "%d-%b-%Y",
    "%d %B %Y",
    "%d/%m/%y",
    "%d-%m-%y",
)
_CENT = Decimal("0.01")


def _clean(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def to_decimal(value: Any) -> Optional[Decimal]:
    """Parse a number such as '₹ 11,800.00' or 'Rs. 5' into a Decimal, else None."""
    text = _clean(value)
    if text is None:
        return None
    text = _CURRENCY.sub("", text).replace(",", "").replace(" ", "")
    if not re.fullmatch(r"[+-]?\d+(\.\d+)?|[+-]?\.\d+", text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def parse_date(value: Any) -> Optional[date]:
    text = _clean(value)
    if text is None:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def normalize(value: Any, kind: str = "auto") -> Optional[str]:
    """Return a canonical string for comparing two reads of the same field.

    None or empty input returns None. Unparseable values fall back to collapsed text,
    so two identical garbage reads still agree and a garbage read never equals a number.
    """
    text = _clean(value)
    if text is None:
        return None

    if kind == "amount":
        number = to_decimal(text)
        if number is not None:
            return str(number.quantize(_CENT, rounding=ROUND_HALF_UP))
        return _collapse(text)
    if kind == "quantity":
        number = to_decimal(text)
        if number is not None:
            return format(number.normalize(), "f")
        return _collapse(text)
    if kind == "date":
        parsed = parse_date(text)
        return parsed.isoformat() if parsed else _collapse(text)
    if kind == "id":
        return re.sub(r"\s+", "", text).upper()
    if kind == "text":
        return _collapse(text)

    number = to_decimal(text)  # "auto"
    if number is not None:
        return format(number.normalize(), "f")
    return _collapse(text)


def agree(a: Any, b: Any, kind: str = "auto") -> bool:
    """True when both reads exist and normalize to the same value."""
    na, nb = normalize(a, kind), normalize(b, kind)
    return na is not None and na == nb
