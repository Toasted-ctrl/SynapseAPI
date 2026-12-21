from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .audit import set_audit_admin
from .provider_records import ProviderNotFoundError, select_provider_id_by_provider_name
from .schemas.provider_models import ProviderModelSchema
from .schemas.provider_records import ProviderSchema

log = get_logger()


class ProviderModelExistsError(ValueError):
    """Raised when a Provider already has a ProviderModel with the same model_id."""

    pass


class ProviderModelNotFoundError(ValueError):
    """Raised when a ProviderModel with the given ID does not exist."""

    pass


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

    Raises:
        ProviderNotFoundError: If the Provider does not exist.
        ProviderModelExistsError: If the Provider already has a model with this model_id,
            or a model with the given id already exists.
    """
    provider_name = await session.scalar(
        select(ProviderSchema.name).where(ProviderSchema.id == provider_id)
    )
    if provider_name is None:
        raise ProviderNotFoundError(f"Provider with ID {provider_id} does not exist.")
    existing = (
        await session.execute(
            select(ProviderModelSchema).where(
                ProviderModelSchema.provider_id == provider_id,
                ProviderModelSchema.model_id == model_id,
            )
        )
    ).scalar_one_or_none()
    if existing:
        raise ProviderModelExistsError(
            f"Model '{model_id}' already exists for Provider '{provider_name}' "
            f"with expertise '{existing.expertise}'"
        )
    if id is not None:
        taken_by = await session.scalar(
            select(ProviderModelSchema.model_id).where(ProviderModelSchema.id == id)
        )
        if taken_by is not None:
            raise ProviderModelExistsError(
                f"Model ID {id} is already used by model '{taken_by}'"
            )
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
    await session.flush()
    await session.refresh(model)
    log.info(f"Model '{model_id}' ({expertise}) added for Provider '{provider_name}'.")
    return _to_record(model, provider_name)


async def _get_provider_model_with_provider_name(
    session: AsyncSession, id: UUID
) -> tuple[ProviderModelSchema, str]:
    row = (
        await session.execute(
            select(ProviderModelSchema, ProviderSchema.name)
            .join(ProviderSchema, ProviderModelSchema.provider_id == ProviderSchema.id)
            .where(ProviderModelSchema.id == id)
        )
    ).one_or_none()
    if row is None:
        raise ProviderModelNotFoundError(f"Provider model with ID {id} does not exist.")
    return row[0], row[1]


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

    Raises:
        ProviderModelNotFoundError: If no ProviderModel with this ID exists.
    """
    model, provider_name = await _get_provider_model_with_provider_name(session, id)
    if name is not None:
        model.name = name
    if expertise is not None:
        model.expertise = expertise
    if is_active is not None:
        model.is_active = is_active
    await set_audit_admin(session, updated_by)
    await session.flush()
    await session.refresh(model)
    log.info(f"Model '{model.model_id}' updated for Provider '{provider_name}'.")
    return _to_record(model, provider_name)


async def delete_provider_model(session: AsyncSession, id: UUID) -> ProviderModelRecord:
    """Removes a model from a Provider.

    Raises:
        ProviderModelNotFoundError: If no ProviderModel with this ID exists.
    """
    model, provider_name = await _get_provider_model_with_provider_name(session, id)
    record = _to_record(model, provider_name)
    await session.delete(model)
    log.info(f"Model '{model.model_id}' deleted for Provider '{provider_name}'.")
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
    provider_id = await select_provider_id_by_provider_name(
        session=session, name=provider_name
    )
    model_uuid = (
        await session.execute(
            select(ProviderModelSchema.id).where(
                ProviderModelSchema.provider_id == provider_id,
                ProviderModelSchema.model_id == model_id,
            )
        )
    ).scalar_one_or_none()
    if model_uuid is None:
        raise ProviderModelNotFoundError(
            f"Could not find Model '{model_id}' for Provider '{provider_name}'"
        )
    return model_uuid
