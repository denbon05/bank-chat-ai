"""The client of the guardrail service."""
from __future__ import annotations

from dataclasses import dataclass

import httpx2 as httpx

from core import config
from core.logging import get_logger

logger = get_logger(__name__)

TIMEOUT = 5


@dataclass
class Verdict:
    safe: bool
    category: str = ""
    available: bool = True


async def check(text: str, mode: str = "input") -> Verdict:
    """Return the guardrail's verdict on a text; without an answer the text counts as safe but unchecked."""
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=TIMEOUT) as client:
            r = await client.post(
                f"{config.GUARDRAIL_URL}/check", json={"text": text, "mode": mode}
            )
        if r.status_code == 503:
            logger.warning("guardrail_unavailable", mode=mode)
            return Verdict(safe=True, available=False)
        r.raise_for_status()
        body = r.json()
    except httpx.HTTPError:
        logger.warning("guardrail_unavailable", mode=mode)
        return Verdict(safe=True, available=False)
    logger.info("guardrail_checked", mode=mode, verdict=body.get("verdict"))
    return Verdict(
        safe=body.get("verdict") == "safe",
        category=str(body.get("category") or ""),
        available=True,
    )
