from http.cookies import SimpleCookie

import pytest
from starlette.responses import Response

from api.v1.auth import _session_cookie
from api.v1.auth._session_cookie import delete_session_cookie, set_session_cookie


def _cookie(response: Response):
    parsed = SimpleCookie()
    parsed.load(response.headers["set-cookie"])
    return parsed["session_id"]


@pytest.mark.parametrize("secure", [True, False])
def test_delete_matches_set_attributes(monkeypatch, secure):
    monkeypatch.setattr(_session_cookie.config, "COOKIE_SECURE", secure)
    monkeypatch.setattr(_session_cookie.config, "COOKIE_MAX_AGE", 3600)
    set_response, delete_response = Response(), Response()

    set_session_cookie(response=set_response, session_id="raw-id")
    delete_session_cookie(response=delete_response)

    set_cookie, deleted_cookie = _cookie(set_response), _cookie(delete_response)
    assert set_cookie.value == "raw-id"
    assert deleted_cookie["max-age"] == "0"
    for attribute in ("path", "domain", "secure", "httponly", "samesite"):
        assert deleted_cookie[attribute] == set_cookie[attribute]
    assert set_cookie["samesite"] == ("none" if secure else "lax")
