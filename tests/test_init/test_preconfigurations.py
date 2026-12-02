import pytest

from database.client import ClientType
from init.preconfigurations import _parse_user_client_type


class TestParseUserClientType:
    def test_defaults_to_user_cli_when_unset(self):
        assert _parse_user_client_type({"client_name": "x"}) is ClientType.USER_CLI

    @pytest.mark.parametrize(
        "client_type", [ClientType.USER_CLI, ClientType.SERVICE_ACCOUNT]
    )
    def test_accepts_user_client_types(self, client_type):
        client = {"client_name": "x", "client_type": client_type.value}
        assert _parse_user_client_type(client) is client_type

    @pytest.mark.parametrize("raw", [ClientType.WEB_APP.value, "User", "bogus"])
    def test_exits_on_non_user_client_type(self, raw):
        with pytest.raises(SystemExit):
            _parse_user_client_type({"client_name": "x", "client_type": raw})
