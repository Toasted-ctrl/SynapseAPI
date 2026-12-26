from types import SimpleNamespace

import asyncpg
import pytest
from db_helpers import (
    CHECK_VIOLATION,
    FOREIGN_KEY_VIOLATION,
    RESTRICT_VIOLATION,
    UNIQUE_VIOLATION,
    integrity_error,
)
from sqlalchemy.dialects.postgresql.asyncpg import (
    AsyncAdapt_asyncpg_connection,
    AsyncAdapt_asyncpg_dbapi,
)
from sqlalchemy.exc import IntegrityError

from database._integrity import is_foreign_key_violation, is_unique_violation
from database.schemas.message_run_usage import MessageRunUsageSchema
from database.schemas.provider_models import ProviderModelSchema

UQ = "uq_some_table_col"


def sqlalchemy_asyncpg_error(sqlstate: str, constraint: str) -> IntegrityError:
    """An IntegrityError produced by SQLAlchemy's own asyncpg error translation,
    so the test breaks if SQLAlchemy changes where the constraint name lives."""
    raw = asyncpg.exceptions.PostgresError.new(
        {"C": sqlstate, "M": "violation", "n": constraint}
    )
    conn = object.__new__(AsyncAdapt_asyncpg_connection)
    conn.dbapi = AsyncAdapt_asyncpg_dbapi(asyncpg)
    conn._connection = SimpleNamespace(is_closed=lambda: False)
    try:
        conn._handle_exception(raw)
    except Exception as adapted:
        return IntegrityError("STATEMENT", {}, adapted)
    raise AssertionError("asyncpg error was not translated")


class TestIsUniqueViolation:
    def test_real_sqlalchemy_asyncpg_error_matches_constraint(self):
        exc = sqlalchemy_asyncpg_error(UNIQUE_VIOLATION, UQ)

        assert is_unique_violation(exc, UQ) is True
        assert is_unique_violation(exc, "other") is False

    def test_real_sqlalchemy_asyncpg_foreign_key_error_is_not_unique(self):
        exc = sqlalchemy_asyncpg_error(FOREIGN_KEY_VIOLATION, "some_fkey")

        assert is_unique_violation(exc) is False

    def test_matches_constraint_on_chained_cause(self):
        assert is_unique_violation(integrity_error(constraint=UQ), UQ) is True

    def test_false_for_other_constraint(self):
        assert is_unique_violation(integrity_error(constraint="other"), UQ) is False

    def test_false_for_other_sqlstate_on_same_constraint(self):
        exc = integrity_error(CHECK_VIOLATION, constraint=UQ)

        assert is_unique_violation(exc, UQ) is False

    def test_false_when_no_constraint_reported(self):
        assert is_unique_violation(integrity_error(), UQ) is False

    def test_any_constraint_when_none_given(self):
        assert is_unique_violation(integrity_error()) is True
        assert is_unique_violation(integrity_error(constraint=UQ)) is True

    def test_asyncpg_shape_constraint_attribute_on_orig(self):
        orig = Exception("integrity violation")
        orig.sqlstate = UNIQUE_VIOLATION
        orig.constraint_name = UQ

        assert is_unique_violation(IntegrityError("STATEMENT", {}, orig), UQ) is True

    @pytest.mark.parametrize("attr", ["sqlstate", "pgcode"])
    def test_psycopg_shape_constraint_via_diag(self, attr):
        orig = Exception("integrity violation")
        setattr(orig, attr, UNIQUE_VIOLATION)
        orig.diag = SimpleNamespace(constraint_name=UQ)

        assert is_unique_violation(IntegrityError("STATEMENT", {}, orig), UQ) is True

    def test_false_when_no_orig(self):
        assert is_unique_violation(IntegrityError("STATEMENT", {}, None)) is False

    def test_false_when_no_sqlstate(self):
        exc = IntegrityError("STATEMENT", {}, Exception("integrity violation"))

        assert is_unique_violation(exc) is False


class TestIsForeignKeyViolation:
    @pytest.mark.parametrize(
        ("sqlstate", "expected"),
        [
            (FOREIGN_KEY_VIOLATION, True),
            (RESTRICT_VIOLATION, True),
            (UNIQUE_VIOLATION, False),
            (CHECK_VIOLATION, False),
        ],
    )
    def test_real_sqlalchemy_asyncpg_errors(self, sqlstate, expected):
        exc = sqlalchemy_asyncpg_error(sqlstate, "some_constraint")

        assert is_foreign_key_violation(exc) is expected


class TestFinancialRecordsAreProtected:
    @pytest.mark.parametrize(
        "column",
        [
            MessageRunUsageSchema.__table__.c.model_uuid,
            ProviderModelSchema.__table__.c.provider_id,
        ],
    )
    def test_referenced_rows_cannot_be_deleted(self, column):
        [foreign_key] = column.foreign_keys

        assert foreign_key.ondelete == "RESTRICT"
