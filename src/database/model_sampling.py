from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .schemas.provider_models_sampling import ProviderModelSamplingSchema

log = get_logger()


async def select_model_sampling_values_by_model_uuid(
    session: AsyncSession, model_uuid: UUID
) -> dict[str, bool]:
    """Returns the sampling parameters recorded for a provider model.

    Includes every recorded parameter, both supported and explicitly unsupported.
    Parameters without a row are absent from the result.

    Args:
        session: Async database session.
        model_uuid: UUID of the provider model to look up.

    Returns:
        Parameter name mapped to whether the model supports it (e.g.
        ``{"temperature": True, "top_k": False}``). Empty if the model has no
        recorded parameters or does not exist.
    """
    rows = (
        await session.execute(
            select(
                ProviderModelSamplingSchema.name,
                ProviderModelSamplingSchema.is_supported,
            ).where(ProviderModelSamplingSchema.model_id == model_uuid)
        )
    ).all()
    return {name: is_supported for name, is_supported in rows}


class ModelSamplingValueConflictError(ValueError):
    """Raised when a model sampling parameter entry already exists for the model UUID."""

    pass


@dataclass(frozen=True)
class ModelSamplingValue:
    """A sampling parameter entry for a provider model.

    Attributes:
        model_id: UUID of the provider model the entry belongs to.
        name: Sampling parameter name (e.g. "temperature", "top_k").
        is_supported: Whether the model accepts this parameter.
    """

    model_id: UUID
    name: str
    is_supported: bool


async def insert_model_sampling_value_by_model_uuid(
    model_id: UUID,
    session: AsyncSession,
    name: str,
    is_supported: bool,
    admin_id: UUID | None = None,
) -> ModelSamplingValue:
    """Record whether a provider model supports a sampling parameter.

    Each (model_id, name) pair can only be inserted once. Use this to record
    both supported and explicitly unsupported parameters.

    Args:
        model_id: UUID of the provider model the parameter applies to.
        session: Async database session. The insert is flushed and refreshed
            but not committed; committing is the caller's responsibility.
        name: Sampling parameter name (e.g. "temperature", "top_k").
        is_supported: Whether the model accepts this parameter.
        admin_id: Administrator user ID recorded in the ``created_by`` and
            ``updated_by`` audit columns, if any.

    Returns:
        The inserted entry as a ModelSamplingValue.

    Raises:
        ModelSamplingValueConflictError: If an entry for ``name`` already
            exists for ``model_id``.
    """
    exists = (
        await session.execute(
            select(ProviderModelSamplingSchema).where(
                ProviderModelSamplingSchema.model_id == model_id,
                ProviderModelSamplingSchema.name == name,
            )
        )
    ).scalar_one_or_none()
    if exists:
        raise ModelSamplingValueConflictError(
            f"Sampling value {name} already exists for model {model_id}"
        )
    s = ProviderModelSamplingSchema(
        model_id=model_id,
        name=name,
        is_supported=is_supported,
        created_by=admin_id,
        updated_by=admin_id,
    )
    session.add(s)
    await session.flush()
    await session.refresh(s)
    log.info(f"Added new sampling value '{s.name}' for model '{s.model_id}'.")
    return ModelSamplingValue(
        model_id=s.model_id, name=s.name, is_supported=s.is_supported
    )
