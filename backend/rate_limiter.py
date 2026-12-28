import hashlib
import os
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Tuple

from fastapi import HTTPException, Request, Response, status
from pymongo import ReturnDocument

from database import rate_limits_collection


def _is_enabled() -> bool:
    return os.getenv("RATE_LIMIT_ENABLED", "true").lower() in ("true", "1", "yes")


def _get_limits() -> Tuple[int, int, int]:
    """Read configurable limits dynamically from env vars."""
    per_ip_minute = max(1, int(os.getenv("RATE_LIMIT_PER_IP_PER_MINUTE", "5")))
    per_ip_daily = max(1, int(os.getenv("RATE_LIMIT_PER_IP_DAILY", "20")))
    global_daily = max(1, int(os.getenv("RATE_LIMIT_GLOBAL_DAILY", "150")))
    return per_ip_minute, per_ip_daily, global_daily


def get_client_ip(request: Request) -> str:
    """Extract client IP safely behind Vercel's proxy headers."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        return real_ip.strip()
    return request.client.host if request.client else "unknown"


def _hash_ip(ip: str) -> str:
    """Store only a short SHA-256 hash so raw visitor IPs aren't persisted."""
    return hashlib.sha256(ip.encode("utf-8")).hexdigest()[:16]


def _windows(now: datetime) -> Dict[str, Any]:
    day_key = now.strftime("%Y-%m-%d")
    minute_key = now.strftime("%Y-%m-%dT%H:%M")

    next_minute = (now.replace(second=0, microsecond=0) + timedelta(minutes=1))
    next_day = (now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1))

    return {
        "day_key": day_key,
        "minute_key": minute_key,
        "minute_expire_at": next_minute + timedelta(minutes=1),
        "day_expire_at": next_day + timedelta(hours=1),
        "retry_after_minute": max(1, int((next_minute - now).total_seconds())),
        "retry_after_day": max(1, int((next_day - now).total_seconds())),
    }


def _increment(doc_id: str, expire_at: datetime) -> int:
    doc = rate_limits_collection.find_one_and_update(
        {"_id": doc_id},
        {
            "$inc": {"count": 1},
            "$setOnInsert": {"expire_at": expire_at},
        },
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return int(doc.get("count", 1))


def _decrement(doc_id: str) -> None:
    try:
        rate_limits_collection.update_one({"_id": doc_id}, {"$inc": {"count": -1}})
    except Exception:
        pass


def _read_count(doc_id: str) -> int:
    doc = rate_limits_collection.find_one({"_id": doc_id}, {"count": 1})
    return int(doc.get("count", 0)) if doc else 0


def _build_headers(
    ip_min_limit: int,
    ip_min_count: int,
    ip_day_limit: int,
    ip_day_count: int,
    global_day_limit: int,
    global_day_count: int,
    retry_after: int = None,
) -> Dict[str, str]:
    headers = {
        "X-RateLimit-Limit-IP-Minute": str(ip_min_limit),
        "X-RateLimit-Remaining-IP-Minute": str(max(0, ip_min_limit - ip_min_count)),
        "X-RateLimit-Limit-IP-Daily": str(ip_day_limit),
        "X-RateLimit-Remaining-IP-Daily": str(max(0, ip_day_limit - ip_day_count)),
        "X-RateLimit-Limit-Global-Daily": str(global_day_limit),
        "X-RateLimit-Remaining-Global-Daily": str(max(0, global_day_limit - global_day_count)),
    }
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return headers


def enforce_rate_limit(request: Request, response: Response) -> None:
    """
    Atomically enforce per-IP burst, per-IP daily, and global daily quotas
    using MongoDB counters with automatic TTL expiration.
    """
    if not _is_enabled():
        return

    ip_min_limit, ip_day_limit, global_day_limit = _get_limits()
    ip_hash = _hash_ip(get_client_ip(request))
    now = datetime.now(timezone.utc)
    w = _windows(now)

    ip_min_key = f"ip_min:{ip_hash}:{w['minute_key']}"
    ip_day_key = f"ip_day:{ip_hash}:{w['day_key']}"
    global_day_key = f"global_day:{w['day_key']}"

    try:
        # 1. Per-IP burst limit (per minute)
        ip_min_count = _increment(ip_min_key, w["minute_expire_at"])
        if ip_min_count > ip_min_limit:
            _decrement(ip_min_key)
            ip_day_count = _read_count(ip_day_key)
            global_day_count = _read_count(global_day_key)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    f"Rate limit reached: max {ip_min_limit} AI queries per minute per IP. "
                    f"Please wait {w['retry_after_minute']}s and try again."
                ),
                headers=_build_headers(
                    ip_min_limit, ip_min_limit,
                    ip_day_limit, ip_day_count,
                    global_day_limit, global_day_count,
                    retry_after=w["retry_after_minute"],
                ),
            )

        # 2. Per-IP daily limit
        ip_day_count = _increment(ip_day_key, w["day_expire_at"])
        if ip_day_count > ip_day_limit:
            _decrement(ip_min_key)
            _decrement(ip_day_key)
            global_day_count = _read_count(global_day_key)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    f"Daily limit reached: max {ip_day_limit} AI queries per day per IP. "
                    "Quota resets at 00:00 UTC."
                ),
                headers=_build_headers(
                    ip_min_limit, ip_min_count - 1,
                    ip_day_limit, ip_day_limit,
                    global_day_limit, global_day_count,
                    retry_after=w["retry_after_day"],
                ),
            )

        # 3. Global daily limit (protects owner's free Gemini/Tavily quota)
        global_day_count = _increment(global_day_key, w["day_expire_at"])
        if global_day_count > global_day_limit:
            _decrement(ip_min_key)
            _decrement(ip_day_key)
            _decrement(global_day_key)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    "Today's shared AI demo quota has been reached. "
                    "Please try again after 00:00 UTC."
                ),
                headers=_build_headers(
                    ip_min_limit, ip_min_count - 1,
                    ip_day_limit, ip_day_count - 1,
                    global_day_limit, global_day_limit,
                    retry_after=w["retry_after_day"],
                ),
            )

        for key, value in _build_headers(
            ip_min_limit, ip_min_count,
            ip_day_limit, ip_day_count,
            global_day_limit, global_day_count,
        ).items():
            response.headers[key] = value
    except HTTPException:
        raise
    except Exception as e:
        print(f"Rate limiter error: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Rate limiter temporarily unavailable. Please try again shortly.",
        )


def get_rate_limit_status(request: Request) -> Dict[str, Any]:
    """Return current rate limit limits and remaining quota without consuming a request."""
    ip_min_limit, ip_day_limit, global_day_limit = _get_limits()
    now = datetime.now(timezone.utc)
    w = _windows(now)

    if not _is_enabled():
        return {"enabled": False}

    ip_hash = _hash_ip(get_client_ip(request))
    ip_min_count = _read_count(f"ip_min:{ip_hash}:{w['minute_key']}")
    ip_day_count = _read_count(f"ip_day:{ip_hash}:{w['day_key']}")
    global_day_count = _read_count(f"global_day:{w['day_key']}")

    return {
        "enabled": True,
        "resets_at_utc": (now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)).isoformat(),
        "per_ip_minute": {
            "limit": ip_min_limit,
            "used": min(ip_min_count, ip_min_limit),
            "remaining": max(0, ip_min_limit - ip_min_count),
        },
        "per_ip_daily": {
            "limit": ip_day_limit,
            "used": min(ip_day_count, ip_day_limit),
            "remaining": max(0, ip_day_limit - ip_day_count),
        },
        "global_daily": {
            "limit": global_day_limit,
            "used": min(global_day_count, global_day_limit),
            "remaining": max(0, global_day_limit - global_day_count),
        },
    }
