from typing import Literal

from starlette.responses import Response

from core.config import config

SESSION_COOKIE_KEY = "session_id"
SESSION_COOKIE_PATH = "/"


def _samesite() -> Literal["none", "lax"]:
    # Browsers only accept SameSite=None on secure cookies.
    return "none" if config.COOKIE_SECURE else "lax"


def set_session_cookie(response: Response, session_id: str) -> None:
    """Stores the session ID in the browser's session cookie."""
    response.set_cookie(
        key=SESSION_COOKIE_KEY,
        value=session_id,
        httponly=True,
        secure=config.COOKIE_SECURE,
        samesite=_samesite(),
        max_age=config.COOKIE_MAX_AGE,
        path=SESSION_COOKIE_PATH,
    )


def delete_session_cookie(response: Response) -> None:
    """Removes the session cookie from the browser. Uses the same attributes as
    set_session_cookie, because browsers only replace a cookie that matches them."""
    response.delete_cookie(
        key=SESSION_COOKIE_KEY,
        httponly=True,
        secure=config.COOKIE_SECURE,
        samesite=_samesite(),
        path=SESSION_COOKIE_PATH,
    )
