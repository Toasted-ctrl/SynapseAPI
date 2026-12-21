from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from database.schemas.provider_records import ProviderSchema
from providers.dataclasses import LangChainCon

log = get_logger()


# TODO: Remove unnecessary database roundtrips.
# TODO: Provider edits should really be audited, add audit trails to schemas + insert, delete, update.


class ProviderConflictError(Exception):
    """Raised when a Provider record already exists in the database."""

    def __init__(self, conflicting_provider_name: str, conflicting_provider_id: UUID):
        self.conflicting_provider_name = conflicting_provider_name
        self.conflicting_provider_id = conflicting_provider_id
        super().__init__(
            f"Provider '{self.conflicting_provider_name}' already exists (id {self.conflicting_provider_id})"
        )


class ProviderNotFoundError(Exception):
    """Raised when a Provider record cannot be found by their Provider ID."""

    def __init__(
        self, provider_id: UUID | None = None, provider_name: str | None = None
    ):
        self.provider_id = provider_id
        self.provider_name = provider_name
        super().__init__(
            f"Unable to find Provider with ID {self.provider_id} or name '{self.provider_name}'"
        )


class NoProvidersFoundError(Exception):
    """Raised when no Providers were found within the query."""

    def __init__(self, message: str = "No Provider records found in the database."):
        super().__init__(message)


@dataclass(frozen=True)
class ProviderRecord:
    id: UUID
    name: str
    base_url: str
    internal: bool
    requires_api_key: bool
    langchain_con: str
    use_responses_api: bool = False
    mac_address: str | None = None
    host: str | None = None


async def insert_provider_record(
    name: str,
    base_url: str,
    internal: bool,
    requires_api_key: bool,
    langchain_con: LangChainCon,
    session: AsyncSession,
    mac_address: str | None = None,
    host: str | None = None,
    id: UUID | None = None,
    use_responses_api: bool = False,
) -> ProviderRecord:
    """Inserts a new ProviderRecord into the database after checking for duplicates.

    This function creates a new ProviderRecord in the database. Before insertion,
    it checks whether a ProviderRecord with the same id, name, base_url or mac_address
    already exists. If a duplicate is found, it raises a `ProviderConflictError`.

    Args:
        name: The name of the ProviderRecord (e.g., "Ollama", "OpenAI").
        base_url: The base URL of the ProviderRecord's API endpoint.
        internal: Boolean indicating whether the ProviderRecord is internal (True) or external (False).
        requires_api_key: Boolean indicating whether the ProviderRecord requires an API key for authentication.
        langchain_con: The LangChain connection type to use with this ProviderRecord (e.g., ChatOllama, ChatOpenAI).
        session: The async SQLAlchemy session to use for database operations.
        mac_address: Optional MAC address associated with the ProviderRecord. Defaults to None.
        host: Optional hostname associated with the ProviderRecord. Defaults to None.
        id: Optional fixed UUID for the ProviderRecord. Provider API keys reference this ID, so
            preconfigured Providers pass a stable one. Generated when None.
        use_responses_api: Whether ChatOpenAI should use the Responses API (/v1/responses)
            for this ProviderRecord. Only set for Providers that implement it. Defaults to False.

    Returns:
        ProviderRecord: A ProviderRecord dataclass instance containing the newly created ProviderRecord's attributes,
                       including the auto-generated ID.

    Raises:
        ProviderConflictError: If a ProviderRecord with the same id, name, base_url or
                            mac_address already exists in the database.

    Example:
        >>> from database.provider_records import insert_provider_record
        >>> from providers.dataclasses import LangChainCon
        >>> from sqlalchemy.ext.asyncio import AsyncSession
        >>>
        >>> async def create_ollama_provider_record(session: AsyncSession):
        ...     provider = await insert_provider_record(
        ...         name="MyOllama",
        ...         base_url="http://localhost:11434",
        ...         internal=True,
        ...         requires_api_key=False,
        ...         langchain_con=LangChainCon.OLLAMA,
        ...         session=session,
        ...         mac_address="00:11:22:33:44:55"
        ...     )
        ...     return provider
    """
    conflicts = [ProviderSchema.name == name, ProviderSchema.base_url == base_url]
    if id is not None:
        conflicts.append(ProviderSchema.id == id)
    if mac_address is not None:
        conflicts.append(ProviderSchema.mac_address == mac_address)
    exists = (
        await session.execute(select(ProviderSchema).where(or_(*conflicts)).limit(1))
    ).scalar_one_or_none()
    if exists:
        raise ProviderConflictError(
            conflicting_provider_name=name, conflicting_provider_id=exists.id
        )
    p = ProviderSchema(
        name=name,
        base_url=base_url,
        langchain_con=langchain_con,
        mac_address=mac_address,
        internal=internal,
        requires_api_key=requires_api_key,
        use_responses_api=use_responses_api,
        host=host,
    )
    if id is not None:
        p.id = id
    session.add(p)
    await session.flush()
    await session.refresh(p)
    log.info(f"Added new Provider {name} with base_url {base_url}.")
    return ProviderRecord(
        id=p.id,
        name=p.name,
        base_url=p.base_url,
        internal=p.internal,
        requires_api_key=p.requires_api_key,
        langchain_con=p.langchain_con,
        use_responses_api=p.use_responses_api,
        mac_address=p.mac_address,
        host=p.host,
    )


async def delete_provider_record_by_id(
    id: UUID, session: AsyncSession
) -> ProviderRecord:
    """Deletes a ProviderRecord from the database by its ID.

    Args:
        id: The UUID of the ProviderRecord to delete.
        session: The async SQLAlchemy session to use for database operations.

    Returns:
        ProviderRecord: The deleted ProviderRecord, for confirmation and logging purposes.

    Raises:
        ProviderNotFoundError: If no ProviderRecord with the given ID exists in the database.

    Example:
        >>> from database.provider_records import delete_provider_record_by_id
        >>> from sqlalchemy.ext.asyncio import AsyncSession
        >>>
        >>> async def remove_provider_record(session: AsyncSession, provider_id: uuid.UUID):
        ...     deleted_record = await delete_provider_record_by_id(id=provider_id, session=session)
        ...     await session.commit()
        ...     return deleted_record
    """
    exists = (
        await session.execute(select(ProviderSchema).where(ProviderSchema.id == id))
    ).scalar_one_or_none()
    if not exists:
        raise ProviderNotFoundError(provider_id=id)
    deleted_record = ProviderRecord(
        id=exists.id,
        name=exists.name,
        base_url=exists.base_url,
        internal=exists.internal,
        requires_api_key=exists.requires_api_key,
        langchain_con=exists.langchain_con,
        use_responses_api=exists.use_responses_api,
        mac_address=exists.mac_address,
        host=exists.host,
    )
    await session.delete(exists)
    log.info(f"Deleted ProviderRecord with ID {id} from database.")
    return deleted_record


async def get_all_provider_records(session: AsyncSession) -> list[ProviderRecord]:
    """Retrieves all Provider records from the database.

    This function queries the provider_records table and returns all Provider records as a list
    of ProviderRecord dataclass instances. If no Provider records exist in the database,
    it raises a NoProvidersFoundError.

    Args:
        session: The async SQLAlchemy session to use for database operations.

    Returns:
        list[ProviderRecord]: A list of ProviderRecord dataclass instances, each containing
            the attributes (id, name, base_url, internal, requires_api_key, langchain_con,
            use_responses_api, mac_address, host) of each Provider from the database.

    Raises:
        NoProvidersFoundError: If no Provider records are found in the database.

    Example:
        >>> from database.provider_records import get_all_provider_records
        >>> from sqlalchemy.ext.asyncio import AsyncSession
        >>>
        >>> async def list_all_providers(session: AsyncSession):
        ...     try:
        ...         provider_records = await get_all_provider_records(session)
        ...         for record in provider_records:
        ...             print(f"Provider: {record.name} at {record.base_url}")
        ...         return provider_records
        ...     except NoProvidersFoundError as e:
        ...         print(f"Error: {e}")
        ...         return []
    """
    records = (await session.execute(select(ProviderSchema))).scalars().all()
    if not records:
        raise NoProvidersFoundError()  # Does not take any arguments.
    return [
        ProviderRecord(
            id=r.id,
            name=r.name,
            base_url=r.base_url,
            internal=r.internal,
            requires_api_key=r.requires_api_key,
            langchain_con=r.langchain_con,
            use_responses_api=r.use_responses_api,
            mac_address=r.mac_address,
            host=r.host,
        )
        for r in records
    ]


async def select_provider_record_by_name(
    name: str, session: AsyncSession
) -> ProviderRecord:
    """Retrieves a single ProviderRecord by its (unique) name.

    Args:
        name: The name of the Provider, e.g. "Anthropic".
        session: The async SQLAlchemy session to use for database operations.

    Returns:
        ProviderRecord: The matching ProviderRecord.

    Raises:
        ProviderNotFoundError: If no Provider with that name exists.
    """
    r = (
        await session.execute(select(ProviderSchema).where(ProviderSchema.name == name))
    ).scalar_one_or_none()
    if not r:
        raise ProviderNotFoundError(provider_name=name)
    return ProviderRecord(
        id=r.id,
        name=r.name,
        base_url=r.base_url,
        internal=r.internal,
        requires_api_key=r.requires_api_key,
        langchain_con=r.langchain_con,
        use_responses_api=r.use_responses_api,
        mac_address=r.mac_address,
        host=r.host,
    )


async def select_provider_id_by_provider_name(session: AsyncSession, name: str) -> UUID:
    """Returns the ID of the Provider with the given name.

    Raises:
        ProviderNotFoundError: If no Provider with this name exists.
    """
    provider_id = (
        await session.execute(
            select(ProviderSchema.id).where(ProviderSchema.name == name)
        )
    ).scalar_one_or_none()
    if provider_id is None:
        raise ProviderNotFoundError(provider_name=name)
    return provider_id
