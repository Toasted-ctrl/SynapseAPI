from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from sqlalchemy import and_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from ._audit import set_audit_admin
from ._integrity import is_foreign_key_violation, is_unique_violation
from .provider_records import ProviderNotFoundError
from .schemas.provider_models import ProviderModelSchema
from .schemas.provider_records import ProviderSchema

log = get_logger()


class ProviderModelConflictError(Exception):
    """Raised when a Provider already has a ProviderModel with the same model_id, or
    when the given ID is already used by another ProviderModel."""

    def __init__(self, model_id: str, provider_name: str, id: UUID | None = None):
        self.model_id = model_id
        self.provider_name = provider_name
        self.id = id
        message = f"Model '{model_id}' for Provider '{provider_name}'"
        if id is not None:
            message += f" or Provider model with ID '{id}'"
        super().__init__(f"{message} already exists")


class ProviderModelInUseError(Exception):
    """Raised when a ProviderModel can't be deleted because it has been used."""

    def __init__(self, id: UUID, model_id: str, provider_name: str):
        self.id = id
        self.model_id = model_id
        self.provider_name = provider_name
        super().__init__(
            f"Model '{model_id}' for Provider '{provider_name}' has been used and "
            "can't be deleted, disable it instead"
        )


class ProviderModelNotFoundError(Exception):
    """Raised when a ProviderModel cannot be found, either by its ID or by its
    model_id and Provider name."""

    def __init__(
        self,
        id: UUID | None = None,
        model_id: str | None = None,
        provider_name: str | None = None,
    ):
        self.id = id
        self.model_id = model_id
        self.provider_name = provider_name
        super().__init__(
            f"Provider model with ID {id} does not exist"
            if id is not None
            else f"Could not find Model '{model_id}' for Provider '{provider_name}'"
        )


@dataclass(frozen=True)
class ProviderModelRecord:
    """A model that is allowed on a specific Provider.

    Attributes:
        id: Unique identifier of this Provider / model combination.
        provider_id: ID of the Provider that serves the model.
        provider_name: Name of the Provider that serves the model.
        expertise: The expertise of the model (e.g. chat_completion, vector_embedding).
        model_id: The model ID as used by the Provider's API (e.g. "claude-opus-5-5").
        name: Human friendly name (e.g. "Claude Opus 5.5").
        is_active: Whether the model may currently be used with this Provider.
        created_at: When the record was created.
        updated_at: When the record was last updated.
    """

    id: UUID
    provider_id: UUID
    provider_name: str
    expertise: str
    model_id: str
    name: str
    is_active: bool
    created_at: datetime
    updated_at: datetime


def _to_record(m: ProviderModelSchema, provider_name: str) -> ProviderModelRecord:
    return ProviderModelRecord(
        id=m.id,
        provider_id=m.provider_id,
        provider_name=provider_name,
        expertise=m.expertise,
        model_id=m.model_id,
        name=m.name,
        is_active=m.is_active,
        created_at=m.created_at,
        updated_at=m.updated_at,
    )


async def _select_model_with_provider_name_by_id(
    session: AsyncSession, id: UUID
) -> tuple[ProviderModelSchema, str]:
    """Raises ProviderModelNotFoundError if no ProviderModel with this ID exists."""
    row = (
        await session.execute(
            select(ProviderModelSchema, ProviderSchema.name)
            .join(ProviderSchema, ProviderModelSchema.provider_id == ProviderSchema.id)
            .where(ProviderModelSchema.id == id)
        )
    ).one_or_none()
    if row is None:
        raise ProviderModelNotFoundError(id=id)
    return row[0], row[1]


async def select_provider_models(
    session: AsyncSession,
    provider_id: UUID | None = None,
    expertise: str | None = None,
    active_only: bool = False,
) -> list[ProviderModelRecord]:
    """Returns all ProviderModels, optionally filtered by Provider, expertise and active state.
    Ordered by Provider name, expertise and model_id."""
    stmt = select(ProviderModelSchema, ProviderSchema.name).join(
        ProviderSchema, ProviderModelSchema.provider_id == ProviderSchema.id
    )
    if provider_id is not None:
        stmt = stmt.where(ProviderModelSchema.provider_id == provider_id)
    if expertise is not None:
        stmt = stmt.where(ProviderModelSchema.expertise == expertise)
    if active_only:
        stmt = stmt.where(ProviderModelSchema.is_active)
    stmt = stmt.order_by(
        ProviderSchema.name, ProviderModelSchema.expertise, ProviderModelSchema.model_id
    )
    rows = (await session.execute(stmt)).all()
    return [_to_record(m, provider_name) for m, provider_name in rows]


async def select_active_models_for_provider(
    session: AsyncSession, provider_name: str
) -> dict[str, dict[str, str]]:
    """Returns the active models of a Provider, grouped by expertise, as model_id -> name.

    Example:
        {"chat_completion": {"claude-opus-5-5": "Claude Opus 5.5", ...}, ...}
        An unknown Provider, or one without active models, returns an empty dict.
    """
    rows = (
        await session.execute(
            select(
                ProviderModelSchema.expertise,
                ProviderModelSchema.model_id,
                ProviderModelSchema.name,
            )
            .join(ProviderSchema, ProviderModelSchema.provider_id == ProviderSchema.id)
            .where(ProviderSchema.name == provider_name, ProviderModelSchema.is_active)
        )
    ).all()
    grouped: dict[str, dict[str, str]] = defaultdict(dict)
    for expertise, model_id, name in rows:
        grouped[expertise][model_id] = name
    return dict(grouped)


async def insert_provider_model(
    session: AsyncSession,
    provider_id: UUID,
    expertise: str,
    model_id: str,
    name: str,
    is_active: bool = True,
    created_by: UUID | None = None,
    id: UUID | None = None,
) -> ProviderModelRecord:
    """Allows a model on a Provider.
    created_by is the ID of the Admin adding the model, None when added by the system
    (e.g. init scripts); the database role is recorded either way.
    id pins the record's ID (e.g. init scripts keeping IDs stable across environments);
    a new one is generated when None.

    Uniqueness is enforced by the database, so there is no separate existence check.
    Wrap the call in a savepoint (session.begin_nested()) to keep using the session
    after a conflict.

    Raises:
        ProviderNotFoundError: If the Provider does not exist.
        ProviderModelConflictError: If the Provider already has a model with this model_id,
            or a model with the given id already exists.
        IntegrityError: Any other integrity violation, re-raised unchanged.
    """
    provider_name = await session.scalar(
        select(ProviderSchema.name).where(ProviderSchema.id == provider_id)
    )
    if provider_name is None:
        raise ProviderNotFoundError(provider_id=provider_id)
    model = ProviderModelSchema(
        **({"id": id} if id is not None else {}),
        provider_id=provider_id,
        expertise=expertise,
        model_id=model_id,
        name=name,
        is_active=is_active,
        created_by=created_by,
        updated_by=created_by,
    )
    session.add(model)
    try:
        # Also loads created_at and updated_at, through INSERT ... RETURNING.
        await session.flush()
    except IntegrityError as e:
        # Any unique constraint: re-inserting a model with a fixed ID violates several
        # at once, and Postgres only reports the first.
        if is_unique_violation(e):
            raise ProviderModelConflictError(
                model_id=model_id, provider_name=provider_name, id=id
            ) from e
        raise
    log.info(f"Model '{model_id}' ({expertise}) added for Provider '{provider_name}'.")
    return _to_record(model, provider_name)


async def update_provider_model(
    session: AsyncSession,
    id: UUID,
    name: str | None = None,
    expertise: str | None = None,
    is_active: bool | None = None,
    updated_by: UUID | None = None,
) -> ProviderModelRecord:
    """Updates a ProviderModel. Fields left as None are not changed.
    Use is_active to enable or disable a model on its Provider without deleting it.
    updated_by is the ID of the Admin making the change, None for a system change. The
    database trigger writes it to `updated_by`, along with the database role.

    The update is a single UPDATE ... RETURNING statement, which also returns the
    updated_at set by the trigger. Nothing is written when no fields are given.

    Raises:
        ProviderModelNotFoundError: If no ProviderModel with this ID exists.
    """
    changes = {
        column: value
        for column, value in (
            ("name", name),
            ("expertise", expertise),
            ("is_active", is_active),
        )
        if value is not None
    }
    if not changes:
        return _to_record(*await _select_model_with_provider_name_by_id(session, id))
    await set_audit_admin(session, updated_by)
    row = (
        await session.execute(
            update(ProviderModelSchema)
            .where(
                ProviderModelSchema.id == id,
                ProviderModelSchema.provider_id == ProviderSchema.id,
            )
            .values(**changes)
            .returning(ProviderModelSchema, ProviderSchema.name)
        )
    ).one_or_none()
    if row is None:
        raise ProviderModelNotFoundError(id=id)
    record = _to_record(row[0], row[1])
    log.info(
        f"Model '{record.model_id}' updated for Provider '{record.provider_name}'."
    )
    return record


async def delete_provider_model(session: AsyncSession, id: UUID) -> ProviderModelRecord:
    """Removes a model that was never used, e.g. one added by mistake, along with its
    pricing and sampling values.

    A model with usage is kept for financial records: disable it instead, with
    update_provider_model. The database enforces this.

    Raises:
        ProviderModelNotFoundError: If no ProviderModel with this ID exists.
        ProviderModelInUseError: If the model has been used.
        IntegrityError: Any other integrity violation, re-raised unchanged.
    """
    model, provider_name = await _select_model_with_provider_name_by_id(session, id)
    record = _to_record(model, provider_name)
    await session.delete(model)
    try:
        await session.flush()
    except IntegrityError as e:
        if is_foreign_key_violation(e):
            raise ProviderModelInUseError(
                id=id, model_id=record.model_id, provider_name=provider_name
            ) from e
        raise
    log.info(f"Model '{record.model_id}' deleted for Provider '{provider_name}'.")
    return record


async def select_provider_model_uuid_by_model_id(
    session: AsyncSession, provider_name: str, model_id: str
) -> UUID:
    """Returns the ID of the ProviderModel matching a Provider name and model_id.

    The lookup ignores is_active, so it also finds models that are disabled.

    Args:
        provider_name: Name of the Provider (e.g. "Anthropic").
        model_id: The model ID as used by the Provider's API (e.g. "claude-opus-5-5").

    Raises:
        ProviderNotFoundError: If no Provider with this name exists.
        ProviderModelNotFoundError: If the Provider has no model with this model_id.
    """
    # Outer join, to tell an unknown Provider (no row) from an unknown model (NULL).
    row = (
        await session.execute(
            select(ProviderSchema.id, ProviderModelSchema.id)
            .outerjoin(
                ProviderModelSchema,
                and_(
                    ProviderModelSchema.provider_id == ProviderSchema.id,
                    ProviderModelSchema.model_id == model_id,
                ),
            )
            .where(ProviderSchema.name == provider_name)
        )
    ).one_or_none()
    if row is None:
        raise ProviderNotFoundError(provider_name=provider_name)
    _, model_uuid = row
    if model_uuid is None:
        raise ProviderModelNotFoundError(model_id=model_id, provider_name=provider_name)
    return model_uuid
