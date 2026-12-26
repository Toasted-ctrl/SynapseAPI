from sqlalchemy.exc import IntegrityError

UNIQUE_VIOLATION = "23505"


def _sqlstate(exc: IntegrityError) -> str | None:
    original = getattr(exc, "orig", None)
    return getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)


def _constraint_name(exc: IntegrityError) -> str | None:
    """The violated constraint's name as reported by the driver, if any.

    - SQLAlchemy's asyncpg adapter wraps the asyncpg error: the wrapper (orig)
      only carries the SQLSTATE, the constraint name lives on orig.__cause__.
    - asyncpg used directly exposes it as orig.constraint_name.
    - psycopg exposes it via orig.diag.constraint_name.
    """
    original = getattr(exc, "orig", None)
    if original is None:
        return None
    for source in (original, getattr(original, "__cause__", None)):
        if source is None:
            continue
        name = getattr(source, "constraint_name", None) or getattr(
            getattr(source, "diag", None), "constraint_name", None
        )
        if name:
            return name
    return None


def is_unique_violation(exc: IntegrityError, constraint: str | None = None) -> bool:
    """Whether the IntegrityError is a Postgres unique violation (SQLSTATE 23505).

    Args:
        exc: The IntegrityError raised by a flush or execute.
        constraint: If given, the violation must also be on this constraint
            (e.g. "uq_users_client_login" or "mcp_access_pkey"). Leave as None
            to match a unique violation on any constraint.

    Returns:
        True if it is a unique violation (on the given constraint, if any),
        False for any other integrity violation (e.g. a foreign key violation).
    """
    if _sqlstate(exc) != UNIQUE_VIOLATION:
        return False
    return constraint is None or _constraint_name(exc) == constraint
