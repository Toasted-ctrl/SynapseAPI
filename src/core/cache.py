from collections.abc import Callable
from typing import Any
from urllib.parse import urlencode

from fastapi import Request, Response
from fastapi_cache import FastAPICache
from fastapi_cache.backends.redis import RedisBackend

from core.config import config
from core.logging import get_logger
from security.hmac import hash_hmac

log = get_logger()

# Cache namespace of the GET endpoints whose responses depend on Provider records,
# Provider keys or Provider models. Cleared whenever an Admin changes one of those.
PROVIDERS_CACHE_NAMESPACE = "providers"


def cache_key_builder(
    func: Callable[..., Any],
    namespace: str = "",
    *,
    request: Request | None = None,
    response: Response | None = None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """Build cache key to store results including hashed api_key, jwt and path.
    Requires request: Request to be included in the main function call.
    Should ONLY be used on non-sensitive GET requests."""

    if request is None:
        raise ValueError(
            f"cache_key_builder requires 'request: Request' on '{func.__name__}'"
        )

    key = config.BLIND_INDEX_HMAC_KEY

    user = kwargs.get("user")
    user_id = hash_hmac(content=str(user.user_id) if user else "Anonymous", key=key)

    api_key = hash_hmac(content=request.headers.get("X-API-Key", "Not Set"), key=key)
    path = request.url.path
    # Sort so that ?a=1&b=2 and ?b=2&a=1 share a cache entry.
    query = urlencode(sorted(request.query_params.multi_items()))
    # fastapi-cache passes '{prefix}:{namespace}', or '{prefix}:' without a namespace.
    # Keeping it at the start lets FastAPICache.clear(namespace=...) find the keys.
    namespace = namespace.rstrip(":")

    cache_key = f"{namespace}:{func.__name__}:{api_key}:{user_id}:{path}?{query}"

    log.debug(f"Full cache key: '{cache_key}'.")

    # TODO: Now the entries are hashed. Do we also need to hash encrypt the output?

    return cache_key


async def clear_providers_cache() -> None:
    """Drops the cached responses in the providers namespace for all Users, so
    Provider and model changes by Admins show up right away.

    Finds the keys with SCAN instead of FastAPICache.clear, which runs KEYS: that
    blocks Redis while it walks every key, and the Redis ACL doesn't allow it.

    Runs before the request's session commits, which only happens after the response
    is sent: a request in between can still cache the old state until it expires.

    A failure to clear is logged, not raised, so it doesn't fail the Admin's change;
    the cached responses expire on their own.
    """
    pattern = f"{FastAPICache.get_prefix()}:{PROVIDERS_CACHE_NAMESPACE}:*"
    try:
        backend = FastAPICache.get_backend()
        if not isinstance(backend, RedisBackend):
            raise TypeError(f"Expected RedisBackend, got {type(backend).__name__}")
        redis = backend.redis
        keys = [key async for key in redis.scan_iter(match=pattern, count=500)]
        if keys:
            await redis.delete(*keys)
        log.debug(f"Cleared {len(keys)} cached responses matching '{pattern}'.")
    except Exception:
        log.exception(
            f"Could not clear the '{PROVIDERS_CACHE_NAMESPACE}' cache; "
            "cached responses stay until they expire."
        )
