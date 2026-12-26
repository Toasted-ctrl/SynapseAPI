from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from ._integrity import is_unique_violation
from .schemas.provider_models_sampling import ProviderModelSamplingSchema

log = get_logger()

PROVIDER_MODEL_SAMPLING_PK = "provider_models_sampling_pkey"


class ModelSamplingRecordConflictError(Exception):
    """Raised when a model sampling parameter entry already exists for the model UUID."""

    def __init__(self, sampling_name: str, model_uuid: UUID):
        self.sampling_name = sampling_name
        self.model_uuid = model_uuid
        super().__init__(
            f"Sampling value '{self.sampling_name}' already exists for model "
            f"'{self.model_uuid}'"
        )


@dataclass(frozen=True)
class ModelSamplingRecord:
    """A sampling parameter entry for a provider model.

    Attributes:
        model_id: UUID of the provider model the entry belongs to.
        name: Sampling parameter name (e.g. "temperature", "top_k").
        is_supported: Whether the model accepts this parameter.
    """

    model_id: UUID
    name: str
    is_supported: bool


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


async def insert_model_sampling_value_by_model_uuid(
    model_id: UUID,
    session: AsyncSession,
    name: str,
    is_supported: bool,
    admin_id: UUID | None = None,
) -> ModelSamplingRecord:
    """Record whether a provider model supports a sampling parameter.

    Each (model_id, name) pair can only be inserted once. Use this to record
    both supported and explicitly unsupported parameters.

    Uniqueness of (model_id, name) is enforced by the database primary key,
    so there is no separate existence check. Wrap the call in a savepoint
    (session.begin_nested()) to keep using the session after a conflict.

    Args:
        model_id: UUID of the provider model the parameter applies to.
        session: Async database session. The insert is flushed but not
            committed; committing is the caller's responsibility.
        name: Sampling parameter name (e.g. "temperature", "top_k").
        is_supported: Whether the model accepts this parameter.
        admin_id: Administrator user ID recorded in the ``created_by`` and
            ``updated_by`` audit columns, if any.

    Returns:
        The inserted entry as a ModelSamplingRecord.

    Raises:
        ModelSamplingRecordConflictError: If an entry for ``name`` already
            exists for ``model_id``.
        IntegrityError: Any other integrity violation (e.g. an unknown
            ``admin_id``), re-raised unchanged.
    """
    s = ProviderModelSamplingSchema(
        model_id=model_id,
        name=name,
        is_supported=is_supported,
        created_by=admin_id,
        updated_by=admin_id,
    )
    session.add(s)
    try:
        await session.flush()
    except IntegrityError as e:
        if is_unique_violation(e, PROVIDER_MODEL_SAMPLING_PK):
            raise ModelSamplingRecordConflictError(
                sampling_name=name, model_uuid=model_id
            ) from e
        raise
    log.info(f"Added new sampling value '{s.name}' for model '{s.model_id}'.")
    return ModelSamplingRecord(
        model_id=s.model_id, name=s.name, is_supported=s.is_supported
    )
