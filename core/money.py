"""Converts money between the whole cents the bank stores and the dollars people read."""
from __future__ import annotations


def to_cents(dollars: float) -> int:
    """Return an amount given in dollars as whole cents."""
    # 2.55 * 100 is 254.99999999999997.
    return round(dollars * 100)


def format_usd(cents: int) -> str:
    """Return the amount as people read it: 300000 is $3,000.00."""
    sign = "-" if cents < 0 else ""
    return f"{sign}${abs(cents) / 100:,.2f}"


def convert_cents_to_dollars(record: dict) -> dict:
    """Return the record with its cents as dollars: amount_cents=590 becomes amount="$5.90"."""
    # A small model that has to turn cents into dollars loses a zero one day.
    return {
        name.removesuffix("_cents"): format_usd(value) if name.endswith("_cents") and value is not None else value
        for name, value in record.items()
    }
