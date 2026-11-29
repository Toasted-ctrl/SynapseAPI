from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from database.schemas.vector_store import VectorStoreSettingsT
from database.schemas.vector_store_collections import VectorStoreCollectionT
from vs.get_vs import VectorStore

log = get_logger()


class VectorStoreAlreadyExistsError(ValueError):
    """Raised when a VectorStoreSettings record with the same ID already exists."""

    pass


class VectorStoreCollectionAlreadyExistsError(ValueError):
    """Raised when a VectorStoreCollection record with the same name already exists."""

    pass


@dataclass(frozen=True)
class VectorStoreRecord:
    """Represents a Vector Store configuration.

    Attributes:
        id: The UUID identifier of the Vector Store.
        encrypted_api_key: The encrypted API key for the Vector Store (nullable).
        vendor: The vendor/ provider name (e.g., "Qdrant", "Weaviate").
        base_url: The base URL of the Vector Store server.
        port: The port number for the Vector Store server (nullable).
    """

    id: UUID | None
    encrypted_api_key: str | None
    vendor: str
    base_url: str
    port: int | None


@dataclass(frozen=True)
class VectorStoreCollectionRecord:
    """Represents a Vector Store Collection configuration.

    Attributes:
        id: The UUID identifier of the collection.
        name: The name of the collection (unique).
        vector_store_id: The UUID of the parent Vector Store.
        e_provider: The embedding provider (e.g., "OpenAI", "Ollama").
        e_model: The embedding model name.
        e_dimensions: The embedding dimensions.
        e_api_key: The encrypted embedding API key.
        scope: The scope/namespace for this collection.
        required_filters: List of required filter fields.
    """

    id: UUID | None
    name: str
    vector_store_id: UUID
    e_provider: str
    e_model: str
    e_dimensions: int
    e_api_key: str
    scope: str
    required_filters: list[str]


@dataclass(frozen=True)
class VectorStoreConfig:
    vs_collection_name: str
    vs_encrypted_api_key: str
    vs_vendor: VectorStore
    vs_base_url: str
    vs_port: int
    e_dimensions: int
    e_provider: str
    e_model: str
    e_api_key: str
    scope: str
    required_filters: list


async def get_vector_store_settings(
    scope: str, session: AsyncSession
) -> VectorStoreConfig:
    """Fetches and returns the Vector Store collection and configuration details,
    to enable building a Vector Store client."""

    log.debug(f"Retrieving Vector Store settings for scope '{scope}' ...")
    col: VectorStoreCollectionT | None = (
        await session.execute(
            select(VectorStoreCollectionT).where(VectorStoreCollectionT.scope == scope)
        )
    ).scalar_one_or_none()

    if not col:
        log.info(f"No Vector Store found with scope '{scope}'.")
        raise ValueError(f"Vector Store with name '{scope}' does not exist ...")

    vs: VectorStoreSettingsT | None = (
        await session.execute(
            select(VectorStoreSettingsT).where(
                VectorStoreSettingsT.id == col.vector_store_id
            )
        )
    ).scalar_one_or_none()

    if not vs:
        log.error(f"No Vector Store instance found with id '{col.vector_store_id}'.")
        raise ValueError(
            f"Vector Store instance with id '{col.vector_store_id}' does not exist."
        )

    log.debug("Returning Vector Store client.")
    return VectorStoreConfig(
        vs_collection_name=col.name,
        e_dimensions=col.e_dimensions,
        e_provider=col.e_provider,
        e_model=col.e_model,
        e_api_key=col.e_api_key,
        vs_encrypted_api_key=vs.encrypted_api_key,
        scope=col.scope,
        vs_vendor=VectorStore(vs.vendor),
        vs_base_url=vs.base_url,
        vs_port=vs.port,
        required_filters=col.required_filters,
    )


async def insert_vector_store_settings_record(
    session: AsyncSession,
    vendor: str,
    base_url: str,
    id: UUID | None = None,
    encrypted_api_key: str | None = None,
    port: int | None = None,
) -> VectorStoreRecord:
    """Inserts a new Vector Store configuration into the database.

    This function creates a new VectorStoreSettingsT record after checking
    if a record with the same ID or vendor+base_url already exists. If a duplicate
    is found, it raises a VectorStoreAlreadyExistsError.

    Args:
        session: The async SQLAlchemy session to use for database operations.
        vendor: The vendor/provider name (e.g., "Qdrant", "Weaviate").
        base_url: The base URL of the Vector Store server.
        id: The UUID identifier for the Vector Store (optional, auto-generated if None).
        encrypted_api_key: The encrypted API key for the Vector Store (nullable, default: None).
        port: The port number for the Vector Store server (nullable, default: None).

    Returns:
        VectorStoreRecord: A dataclass instance containing the newly created
            Vector Store's attributes.

    Raises:
        VectorStoreAlreadyExistsError: If a VectorStoreSettingsT record with the
            same ID or vendor+base_url combination already exists in the database.

    Example:
        >>> from database.vector_store import insert_vector_store_settings_record
        >>> from sqlalchemy.ext.asyncio import AsyncSession
        >>> import uuid
        >>>
        >>> async def create_qdrant_store(session: AsyncSession):
        ...     vs_record = await insert_vector_store_settings_record(
        ...         session=session,
        ...         vendor="Qdrant",
        ...         base_url="http://localhost:6333",
        ...         id=uuid.uuid4(),
        ...         encrypted_api_key="encrypted_key_here",
        ...         port=6333,
        ...     )
        ...     return vs_record
        >>>
        >>> async def create_qdrant_store_auto_id(session: AsyncSession):
        ...     vs_record = await insert_vector_store_settings_record(
        ...         session=session,
        ...         vendor="Qdrant",
        ...         base_url="http://localhost:6333",
        ...         encrypted_api_key="encrypted_key_here",
        ...         port=6333,
        ...     )
        ...     return vs_record
    """
    # Check for duplicates: by ID if provided, or by vendor+base_url
    if id is not None:
        exists = (
            await session.execute(
                select(VectorStoreSettingsT).where(VectorStoreSettingsT.id == id)
            )
        ).scalar_one_or_none()
        if exists:
            raise VectorStoreAlreadyExistsError(
                f"Vector Store with ID '{id}' already exists"
            )
    # Also check by vendor+base_url to prevent duplicate vector stores
    exists = (
        await session.execute(
            select(VectorStoreSettingsT).where(
                VectorStoreSettingsT.vendor == vendor,
                VectorStoreSettingsT.base_url == base_url,
            )
        )
    ).scalar_one_or_none()
    if exists:
        raise VectorStoreAlreadyExistsError(
            f"Vector Store with vendor '{vendor}', URL '{base_url}' already exists"
        )
    vs = VectorStoreSettingsT(
        id=id,
        encrypted_api_key=encrypted_api_key,
        vendor=vendor,
        base_url=base_url,
        port=port,
    )
    session.add(vs)
    await session.flush()
    await session.refresh(vs)
    log.info(f"Added new Vector Store, vendor '{vendor}', URL '{base_url}'.")
    return VectorStoreRecord(
        id=vs.id,
        encrypted_api_key=vs.encrypted_api_key,
        vendor=vs.vendor,
        base_url=vs.base_url,
        port=vs.port,
    )


async def insert_vector_store_collection_record(
    session: AsyncSession,
    name: str,
    vector_store_id: UUID,
    e_provider: str,
    e_model: str,
    e_dimensions: int,
    e_api_key: str,
    scope: str,
    id: UUID | None = None,
    required_filters: list[str] | None = None,
) -> VectorStoreCollectionRecord:
    """Inserts a new Vector Store Collection configuration into the database.

    This function creates a new VectorStoreCollectionT record after checking
    if a record with the same name already exists (name is unique). If a duplicate
    is found, it raises a VectorStoreCollectionAlreadyExistsError.

    Args:
        session: The async SQLAlchemy session to use for database operations.
        name: The unique name of the collection.
        vector_store_id: The UUID of the parent Vector Store.
        e_provider: The embedding provider (e.g., "OpenAI", "Ollama").
        e_model: The embedding model name.
        e_dimensions: The embedding dimensions.
        e_api_key: The encrypted embedding API key.
        scope: The scope/namespace for this collection.
        id: The UUID identifier for the collection (optional, auto-generated if None).
        required_filters: List of required filter fields (default: empty list).

    Returns:
        VectorStoreCollectionRecord: A dataclass instance containing the newly created
            Vector Store Collection's attributes.

    Raises:
        VectorStoreCollectionAlreadyExistsError: If a VectorStoreCollectionT record with
            the same name already exists in the database.

    Example:
        >>> from database.vector_store import insert_vector_store_collection_record
        >>> from sqlalchemy.ext.asyncio import AsyncSession
        >>> import uuid
        >>>
        >>> async def create_collection(session: AsyncSession, vector_store_id: UUID):
        ...     col_record = await insert_vector_store_collection_record(
        ...         session=session,
        ...         name="my_collection",
        ...         vector_store_id=vector_store_id,
        ...         e_provider="OpenAI",
        ...         e_model="text-embedding-3-small",
        ...         e_dimensions=1536,
        ...         e_api_key="enc_key_here",
        ...         scope="default",
        ...     )
        ...     return col_record
    """
    # Check by name (name is unique in the schema)
    exists = (
        await session.execute(
            select(VectorStoreCollectionT).where(VectorStoreCollectionT.name == name)
        )
    ).scalar_one_or_none()
    if exists:
        raise VectorStoreCollectionAlreadyExistsError(
            f"Vector Store Collection with name '{name}' already exists"
        )
    col = VectorStoreCollectionT(
        id=id,
        name=name,
        vector_store_id=vector_store_id,
        e_provider=e_provider,
        e_model=e_model,
        e_dimensions=e_dimensions,
        e_api_key=e_api_key,
        scope=scope,
        required_filters=required_filters or [],
    )
    session.add(col)
    await session.flush()
    await session.refresh(col)
    log.info(f"Added new Vector Store Collection '{name}' with scope '{scope}'.")
    return VectorStoreCollectionRecord(
        id=col.id,
        name=col.name,
        vector_store_id=col.vector_store_id,
        e_provider=col.e_provider,
        e_model=col.e_model,
        e_dimensions=col.e_dimensions,
        e_api_key=col.e_api_key,
        scope=col.scope,
        required_filters=col.required_filters,
    )
