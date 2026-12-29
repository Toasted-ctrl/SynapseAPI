import pytest
from db_helpers import fake_decrypt, fake_encrypt


@pytest.fixture
def fake_crypto(monkeypatch):
    """Replaces encrypt/decrypt in every database module with a reversible fake."""
    import database.person
    import database.provider_keys
    import database.transcription
    import database.user
    import database.user_skills

    for module in (
        database.person,
        database.provider_keys,
        database.transcription,
        database.user,
        database.user_skills,
    ):
        if hasattr(module, "encrypt"):
            monkeypatch.setattr(module, "encrypt", fake_encrypt)
        if hasattr(module, "decrypt"):
            monkeypatch.setattr(module, "decrypt", fake_decrypt)
