import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from sqlalchemy.exc import IntegrityError, NoResultFound

UNIQUE_VIOLATION = "23505"
FOREIGN_KEY_VIOLATION = "23503"
RESTRICT_VIOLATION = "23001"
CHECK_VIOLATION = "23514"


def integrity_error(
    sqlstate: str = UNIQUE_VIOLATION, constraint: str | None = None
) -> IntegrityError:
    """IntegrityError shaped as SQLAlchemy raises it on the asyncpg driver: orig is
    SQLAlchemy's adapter error carrying only the SQLSTATE, and the original asyncpg
    error, with the violated constraint's name, is chained as orig.__cause__."""
    cause = Exception("asyncpg error")
    cause.sqlstate = sqlstate
    cause.constraint_name = constraint
    orig = Exception("adapted error")
    orig.sqlstate = orig.pgcode = sqlstate
    orig.__cause__ = cause
    return IntegrityError("STATEMENT", {}, orig)


def fake_encrypt(content: str) -> str:
    return f"enc:{content}"


def fake_decrypt(content: str) -> str:
    return content.removeprefix("enc:")


def make_session(execute=(), scalar=(), scalars=()):
    """Mock AsyncSession. Each argument is the ordered list of values returned by
    successive execute().scalar_one_or_none() / scalar_one() / one_or_none() / one(), scalar(), and
    scalars().all() calls. scalar_one() and one() raise NoResultFound for a None row."""
    session = MagicMock()
    session.added = []

    def _execute_result(row):
        result = MagicMock()
        result.scalar_one_or_none.return_value = row
        result.one_or_none.return_value = row
        if row is None:
            result.scalar_one.side_effect = NoResultFound()
            result.one.side_effect = NoResultFound()
        else:
            result.scalar_one.return_value = row
            result.one.return_value = row
        result.all.return_value = row
        result.scalars.return_value = result
        return result

    def _scalars_result(rows):
        result = MagicMock()
        result.all.return_value = rows
        return result

    async def _flush():
        # Mimic the database assigning primary keys and server defaults on flush.
        for obj in session.added:
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            if getattr(obj, "created_date", None) is None:
                obj.created_date = datetime.now()
            if getattr(obj, "created_at", None) is None:
                obj.created_at = datetime.now()
            if getattr(obj, "updated_at", None) is None:
                obj.updated_at = datetime.now()

    session.execute = AsyncMock(
        side_effect=[_execute_result(r) for r in execute] or [_execute_result(None)]
    )
    session.scalar = AsyncMock(side_effect=list(scalar) or [None])
    session.scalars = AsyncMock(
        side_effect=[_scalars_result(r) for r in scalars] or [_scalars_result([])]
    )
    session.add = MagicMock(side_effect=session.added.append)
    session.flush = AsyncMock(side_effect=_flush)
    session.refresh = AsyncMock()
    session.delete = AsyncMock()
    session.begin_nested = AsyncMock()
    session.commit = AsyncMock()
    return session


def params(mock_call) -> list:
    """Bound parameter values of the SQL statement passed in a mock call."""
    return list(mock_call.args[0].compile().params.values())


def row(**kwargs) -> SimpleNamespace:
    # For user_skills compatibility, add is_encrypted=False if not present
    if "is_encrypted" not in kwargs and "description" in kwargs:
        kwargs["is_encrypted"] = False
    return SimpleNamespace(**kwargs)
