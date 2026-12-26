from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from vs.get_vs import VectorStore

from ._integrity import is_unique_violation
from .schemas.vector_store import VectorStoreSchema
from .schemas.vector_store_collections import VectorStoreCollectionSchema

log = get_logger()


class VectorStoreAlreadyExistsError(Exception):
    """Raised when a Vector Store with the same ID or vendor and base URL already exists."""

    def __init__(self, vendor: str, base_url: str, id: UUID | None):
        self.vendor = vendor
        self.base_url = base_url
        self.id = id
        super().__init__(
            f"Vector Store with ID '{self.id}' or vendor '{self.vendor}' and URL "
            f"'{self.base_url}' already exists"
        )


class VectorStoreCollectionAlreadyExistsError(Exception):
    """Raised when a Vector Store collection with the same ID, name or scope already exists."""

    def __init__(self, name: str, scope: str, id: UUID | None):
        self.name = name
        self.scope = scope
        self.id = id
        super().__init__(
            f"Vector Store collection with ID '{self.id}', name '{self.name}' or "
            f"scope '{self.scope}' already exists"
        )


class VectorStoreCollectionNotFoundError(Exception):
    """Raised when no Vector Store collection is configured for a scope."""

    def __init__(self, scope: str):
        self.scope = scope
        super().__init__(
            f"Vector Store collection with scope '{self.scope}' does not exist"
        )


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

    id: UUID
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
        embedding_provider: The embedding provider (e.g., "OpenAI", "Ollama").
        embedding_model: The embedding model name.
        embedding_dimensions: The embedding dimensions.
        embedding_encrypted_api_key: The encrypted embedding API key.
        scope: The scope/namespace for this collection (unique).
        required_metadata: Metadata keys every document in the collection must have.
    """

    id: UUID
    name: str
    vector_store_id: UUID
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int
    embedding_encrypted_api_key: str
    scope: str
    required_metadata: list[str]


@dataclass(frozen=True)
class VectorStoreConfig:
    """A Vector Store collection joined with its Vector Store, everything needed to
    build a Vector Store client."""

    vs_collection_name: str
    vs_encrypted_api_key: str | None
    vs_vendor: VectorStore
    vs_base_url: str
    vs_port: int | None
    embedding_dimensions: int
    embedding_provider: str
    embedding_model: str
    embedding_encrypted_api_key: str
    scope: str
    required_metadata: list[str]


async def select_vector_store_config_by_scope(
    scope: str, session: AsyncSession
) -> VectorStoreConfig:
    """Returns the Vector Store collection for the scope together with its Vector
    Store's connection details, in a single query.

    Raises:
        VectorStoreCollectionNotFoundError: If no collection is configured for
            the scope.
    """
    log.debug(f"Retrieving Vector Store configuration for scope '{scope}'...")
    row = (
        await session.execute(
            select(
                VectorStoreCollectionSchema.name,
                VectorStoreCollectionSchema.embedding_dimensions,
                VectorStoreCollectionSchema.embedding_provider,
                VectorStoreCollectionSchema.embedding_model,
                VectorStoreCollectionSchema.embedding_encrypted_api_key,
                VectorStoreCollectionSchema.scope,
                VectorStoreCollectionSchema.required_metadata,
                VectorStoreSchema.encrypted_api_key,
                VectorStoreSchema.vendor,
                VectorStoreSchema.base_url,
                VectorStoreSchema.port,
            )
            .join(
                VectorStoreSchema,
                VectorStoreSchema.id == VectorStoreCollectionSchema.vector_store_id,
            )
            .where(VectorStoreCollectionSchema.scope == scope)
        )
    ).one_or_none()

    if row is None:
        log.info(f"No Vector Store collection found with scope '{scope}'.")
        raise VectorStoreCollectionNotFoundError(scope=scope)

    return VectorStoreConfig(
        vs_collection_name=row.name,
        embedding_dimensions=row.embedding_dimensions,
        embedding_provider=row.embedding_provider,
        embedding_model=row.embedding_model,
        embedding_encrypted_api_key=row.embedding_encrypted_api_key,
        vs_encrypted_api_key=row.encrypted_api_key,
        scope=row.scope,
        vs_vendor=VectorStore(row.vendor),
        vs_base_url=row.base_url,
        vs_port=row.port,
        required_metadata=row.required_metadata,
    )


async def insert_vector_store_settings_record(
    session: AsyncSession,
    vendor: str,
    base_url: str,
    id: UUID | None = None,
    encrypted_api_key: str | None = None,
    port: int | None = None,
) -> VectorStoreRecord:
    """Inserts a new Vector Store configuration.

    The row is only flushed, not committed; the caller owns the transaction.
    Uniqueness of the ID and of (vendor, base_url) is enforced by the database,
    so there is no separate existence check. Wrap the call in a savepoint
    (session.begin_nested()) to keep using the session after a conflict.

    Args:
        session: The async SQLAlchemy session to use for database operations.
        vendor: The vendor/provider name (e.g., "qdrant").
        base_url: The base URL of the Vector Store server.
        id: The UUID identifier for the Vector Store (optional, auto-generated if None).
        encrypted_api_key: The encrypted API key for the Vector Store (nullable, default: None).
        port: The port number for the Vector Store server (nullable, default: None).

    Returns:
        The newly created Vector Store.

    Raises:
        VectorStoreAlreadyExistsError: If a Vector Store with the same ID or
            vendor and base URL already exists.
        IntegrityError: Any other integrity violation (e.g. an unsupported
            vendor), re-raised unchanged.
    """
    vs = VectorStoreSchema(
        id=id,
        encrypted_api_key=encrypted_api_key,
        vendor=vendor,
        base_url=base_url,
        port=port,
    )
    session.add(vs)
    try:
        await session.flush()
    except IntegrityError as e:
        if is_unique_violation(e):
            raise VectorStoreAlreadyExistsError(
                vendor=vendor, base_url=base_url, id=id
            ) from e
        raise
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
    embedding_provider: str,
    embedding_model: str,
    embedding_dimensions: int,
    embedding_encrypted_api_key: str,
    scope: str,
    id: UUID | None = None,
    required_metadata: list[str] | None = None,
) -> VectorStoreCollectionRecord:
    """Inserts a new Vector Store collection configuration.

    The row is only flushed, not committed; the caller owns the transaction.
    Uniqueness of the ID, name and scope is enforced by the database, so there
    is no separate existence check. Wrap the call in a savepoint
    (session.begin_nested()) to keep using the session after a conflict.

    Args:
        session: The async SQLAlchemy session to use for database operations.
        name: The unique name of the collection.
        vector_store_id: The UUID of the parent Vector Store.
        embedding_provider: The embedding provider (e.g., "OpenAI", "Ollama").
        embedding_model: The embedding model name.
        embedding_dimensions: The embedding dimensions.
        embedding_encrypted_api_key: The encrypted embedding API key.
        scope: The unique scope/namespace for this collection.
        id: The UUID identifier for the collection (optional, auto-generated if None).
        required_metadata: Metadata keys every document in the collection must
            have (default: empty list).

    Returns:
        The newly created Vector Store collection.

    Raises:
        VectorStoreCollectionAlreadyExistsError: If a collection with the same ID,
            name or scope already exists.
        IntegrityError: Any other integrity violation (e.g. a vector_store_id
            that does not exist), re-raised unchanged.
    """
    col = VectorStoreCollectionSchema(
        id=id,
        name=name,
        vector_store_id=vector_store_id,
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        embedding_dimensions=embedding_dimensions,
        embedding_encrypted_api_key=embedding_encrypted_api_key,
        scope=scope,
        required_metadata=required_metadata or [],
    )
    session.add(col)
    try:
        await session.flush()
    except IntegrityError as e:
        if is_unique_violation(e):
            raise VectorStoreCollectionAlreadyExistsError(
                name=name, scope=scope, id=id
            ) from e
        raise
    log.info(f"Added new Vector Store collection '{name}' with scope '{scope}'.")
    return VectorStoreCollectionRecord(
        id=col.id,
        name=col.name,
        vector_store_id=col.vector_store_id,
        embedding_provider=col.embedding_provider,
        embedding_model=col.embedding_model,
        embedding_dimensions=col.embedding_dimensions,
        embedding_encrypted_api_key=col.embedding_encrypted_api_key,
        scope=col.scope,
        required_metadata=col.required_metadata,
    )
