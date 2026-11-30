from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from database.schemas.model_sampling import ModelSamplingT
from database.schemas.models import ModelsT

log = get_logger()


class ModelAlreadyExistsError(ValueError):
    """Raised when a Model with the same name is already registered."""

    pass


class ModelNotFoundError(ValueError):
    """Raised when a Model with the given name is not registered."""

    pass


class ModelSamplingAlreadyExistsError(ValueError):
    """Raised when a ModelSampling entry with the same (name, provider, parameter) already exists."""

    pass


async def get_models_by_expertise(session: AsyncSession, expertise: str) -> list[str]:

    models = (
        await session.scalars(select(ModelsT).where(ModelsT.expertise == expertise))
    ).all()

    return [m.name for m in models]


@dataclass(frozen=True)
class ModelWithExpertise:
    """Represents a model with its associated expertise.

    Attributes:
        model_name: The name of the model.
        expertise: The expertise category of the model (e.g., chat_completion, translation).
        created_date: The datetime when the model was created.
    """

    model_name: str
    expertise: str
    created_date: datetime


async def insert_model_with_expertise(
    session: AsyncSession, model_name: str, expertise: str
) -> ModelWithExpertise:
    """Insert a new model with a specific expertise to the database.

    Args:
        session: The async database session.
        model_name: The name of the model to insert.
        expertise: The expertise category for the model.

    Returns:
        ModelWithExpertise: The created model with its metadata.

    Raises:
        ModelAlreadyExistsError: If a model with the same name already exists.
            The model name is the primary key, so a name can only have one expertise.
    """
    existing = (
        await session.execute(select(ModelsT).where(ModelsT.name == model_name))
    ).scalar_one_or_none()
    if existing:
        raise ModelAlreadyExistsError(
            f"Model {model_name} already exists with expertise {existing.expertise}"
        )
    model = ModelsT(name=model_name, expertise=expertise)
    session.add(model)
    await session.flush()
    await session.refresh(model)
    log.info(f"Model '{model_name}' with expertise '{expertise}' added.")
    return ModelWithExpertise(
        model_name=model.name,
        expertise=model.expertise,
        created_date=model.created_date,
    )


async def delete_model_by_name(
    session: AsyncSession, model_name: str
) -> ModelWithExpertise:
    """Delete a model from the database.

    Args:
        session: The async database session.
        model_name: The name of the model to delete.

    Returns:
        ModelWithExpertise: The deleted model, so callers know which expertise it had.

    Raises:
        ModelNotFoundError: If no model with that name exists.
    """
    model = (
        await session.execute(select(ModelsT).where(ModelsT.name == model_name))
    ).scalar_one_or_none()
    if not model:
        raise ModelNotFoundError(f"Model {model_name} does not exist")
    await session.delete(model)
    return ModelWithExpertise(
        model_name=model.name,
        expertise=model.expertise,
        created_date=model.created_date,
    )


@dataclass(frozen=True)
class ModelSamplingRecord:
    """Represents a model sampling configuration.

    Attributes:
        name: The name of the model.
        provider: The provider of the model.
        parameter: The sampling parameter (e.g., temperature, top_p).
        supported: Whether the parameter is supported.
    """

    name: str
    provider: str
    parameter: str
    supported: bool


async def insert_model_sampling_record(
    session: AsyncSession,
    name: str,
    provider: str,
    parameter: str,
    supported: bool = True,
) -> ModelSamplingRecord:
    """Insert a new model sampling configuration record to the database.

    Args:
        session: The async database session.
        name: The name of the model.
        provider: The provider of the model.
        parameter: The sampling parameter (e.g., temperature, top_p, top_k).
        supported: Whether the parameter is supported (default: True).

    Returns:
        ModelSamplingRecord: The created model sampling configuration.

    Raises:
        ModelSamplingAlreadyExistsError: If a configuration with the same
            (name, provider, parameter) combination already exists.
    """
    existing = (
        await session.execute(
            select(ModelSamplingT).where(
                ModelSamplingT.name == name,
                ModelSamplingT.provider == provider,
                ModelSamplingT.parameter == parameter,
            )
        )
    ).scalar_one_or_none()
    if existing:
        raise ModelSamplingAlreadyExistsError(
            f"ModelSampling entry for model '{name}' ({provider}), parameter: {parameter} already exists"
        )
    sampling = ModelSamplingT(
        name=name,
        provider=provider,
        parameter=parameter,
        supported=supported,
    )
    session.add(sampling)
    await session.flush()
    await session.refresh(sampling)
    log.info(
        f"Adding sampling parameter '{parameter}' for model '{name}' ({provider})."
    )
    return ModelSamplingRecord(
        name=sampling.name,
        provider=sampling.provider,
        parameter=sampling.parameter,
        supported=sampling.supported,
    )
