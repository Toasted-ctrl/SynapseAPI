from unittest.mock import patch

import pytest
from fastapi import HTTPException

from security.google import VerifiedGoogleUser, verify_google_token

TOKEN = "header.payload.signature"

CLAIMS = {
    "iss": "https://accounts.google.com",
    "sub": "google-sub",
    "email": "jane@example.com",
    "email_verified": True,
    "given_name": "Jane",
    "family_name": "Doe",
}


@pytest.fixture
def verify_oauth2_token():
    with patch("security.google.google_id_token.verify_oauth2_token") as mock:
        yield mock


class TestVerifyGoogleToken:
    def test_returns_verified_user(self, verify_oauth2_token):
        verify_oauth2_token.return_value = CLAIMS

        result = verify_google_token(token=TOKEN)

        assert result == VerifiedGoogleUser(
            iss="https://accounts.google.com",
            sub="google-sub",
            email="jane@example.com",
            email_verified=True,
            first_name="Jane",
            last_name="Doe",
        )

    def test_rejects_invalid_token(self, verify_oauth2_token):
        verify_oauth2_token.side_effect = ValueError("bad signature")

        with pytest.raises(HTTPException) as exc_info:
            verify_google_token(token=TOKEN)

        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "Invalid Google ID token"

    @pytest.mark.parametrize(
        "email_verified",
        [
            pytest.param(False, id="false"),
            pytest.param(None, id="missing"),
            pytest.param("true", id="string-not-bool"),
        ],
    )
    def test_rejects_unverified_email(self, verify_oauth2_token, email_verified):
        claims = {**CLAIMS, "email_verified": email_verified}
        if email_verified is None:
            del claims["email_verified"]
        verify_oauth2_token.return_value = claims

        with pytest.raises(HTTPException) as exc_info:
            verify_google_token(token=TOKEN)

        assert exc_info.value.status_code == 401
        assert "not verified" in exc_info.value.detail
