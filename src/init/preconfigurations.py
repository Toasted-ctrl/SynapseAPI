import json
import os
import uuid

from sqlalchemy import select

from core.logging import get_logger
from core.model_types import ModelType
from database.client import (
    ClientRecordAlreadyExistsError,
    ClientRecordInsert,
    ClientType,
    insert_client_record,
)
from database.mcps import MCPNameConflictError, MCPRecord, insert_mcp_record
from database.models import (
    ModelSamplingAlreadyExistsError,
    ProviderModelExistsError,
    insert_model_sampling_record,
    insert_provider_model,
)
from database.providers import (
    ProviderExistsError,
    ProviderNotFoundError,
    get_provider_record_by_name,
    insert_provider_record,
)
from database.schemas.clients import ClientSchema
from database.schemas.persons_users import PersonsT, UsersT
from database.schemas.providers import ProviderSchema
from database.schemas.user_keys import UserKeysT
from database.session import get_db_session_ctx
from database.vector_store import (
    VectorStoreAlreadyExistsError,
    VectorStoreCollectionAlreadyExistsError,
    insert_vector_store_collection_record,
    insert_vector_store_settings_record,
)
from security.encryption import encrypt
from security.hash import get_hash_sha256

log = get_logger()


def _load_preconfigured_data(filename: str) -> dict:
    """Load a JSON preconfiguration file from the module directory.

    Attempts to locate and load the specified file from the same directory as this module.
    The file must exist and contain valid JSON data.

    Args:
        filename: Name of the JSON file to load (relative to module directory).

    Returns:
        dict: The parsed JSON data from the file.

    Raises:
        SystemExit: Exits with code 1 if the file cannot be found, after logging an error.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, filename)
    if not os.path.exists(file_path):
        log.error(f"Unable to locate '{filename}', shutting down ...")
        raise SystemExit(1)
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
        log.info(f"Loaded '{filename}'.")
    return data


async def create_preconfigured_providers() -> None:
    """Loads the configure_init_providers.json file and adds all preconfigured providers to the database.

    Each provider should have a fixed 'id': user API keys reference the provider by this ID,
    so it must stay the same across environments and re-seeds."""

    data = _load_preconfigured_data(filename="configure_init_providers.json")
    providers = data.get("providers", [])
    if not isinstance(providers, list):
        log.error(
            "'providers' in configure_init_providers.json must be a list, shutting down..."
        )
        raise SystemExit(1)
    if not providers:
        log.info("No Providers to configure, skipping...")
        return
    async with get_db_session_ctx() as session:
        for provider in providers:
            name = provider.get("name")
            if not name:
                log.error("Provider missing required 'name' field, skipping...")
                continue
            raw_id = provider.get("id")
            if raw_id is None:
                log.warning(
                    f"Provider '{name}' has no 'id' in configure_init_providers.json, "
                    "a random one will be generated..."
                )
            try:
                provider_id = uuid.UUID(raw_id) if raw_id is not None else None
            except ValueError:
                log.error(
                    f"Provider '{name}' has an invalid 'id' '{raw_id}', skipping..."
                )
                continue
            try:
                await insert_provider_record(
                    session=session,
                    id=provider_id,
                    name=name,
                    langchain_con=provider.get("langchain_con"),
                    base_url=provider.get("base_url"),
                    internal=provider.get("internal"),
                    requires_api_key=provider.get("requires_api_key"),
                    host=provider.get("host"),
                    mac_address=provider.get("mac_address"),
                )
            except ProviderExistsError as e:
                log.info(f"{e}, skipping.")


async def create_preconfigured_vector_store() -> None:
    """Loads the configure_init_vs.json file and adds all preconfigured vector stores to the database.
    Will force a shutdown if the file is missing."""

    data = _load_preconfigured_data(filename="configure_init_vs.json")
    if not data:
        log.error(
            "'configure_init_vs.json' is empty or missing - no Vector Stores will be configured."
        )
        return
    for vs in data:
        async with get_db_session_ctx() as session:
            try:
                await insert_vector_store_settings_record(
                    session=session,
                    vendor=vs.get("vendor"),
                    base_url=vs.get("base_url"),
                    id=uuid.UUID(vs.get("id")),
                    encrypted_api_key=encrypt(vs.get("api_key")),
                    port=vs.get("port"),
                )
            except VectorStoreAlreadyExistsError as e:
                log.info(f"{e}, skipping.")


async def create_preconfigured_vector_store_collections() -> None:
    """Loads the configure_init_vs_colections.json file and adds all preconfigured collections to the database.
    Will force a shutdown if the file is missing."""

    data = _load_preconfigured_data(filename="configure_init_vs_collections.json")
    if not data:
        log.error(
            "'configure_init_vs_collections.json' is empty or missing - no collections will be configured."
        )
        return

    async with get_db_session_ctx() as session:
        for col in data:
            try:
                await insert_vector_store_collection_record(
                    session=session,
                    name=col.get("name"),
                    vector_store_id=uuid.UUID(col.get("vector_store_id")),
                    e_provider=col.get("embedding_provider"),
                    e_model=col.get("embedding_model"),
                    e_dimensions=col.get("embedding_dimensions"),
                    e_api_key=encrypt(col.get("api_key")),
                    scope=col.get("scope"),
                    id=uuid.UUID(col.get("id")),
                    required_filters=col.get("required_filters"),
                )
            except VectorStoreCollectionAlreadyExistsError as e:
                log.info(f"{e}, skipping.")


async def create_preconfigured_application_clients() -> None:
    """Loads the configure_init_clients.json file and adds all preconfigured application clients to the database.
    Will force a shutdown if the file is missing."""

    data = _load_preconfigured_data(filename="configure_init_clients.json")
    clients = data.get("applications")
    if clients is None:
        log.info(
            "No application clients configured in configure_init_clients.json, skipping."
        )
        return
    async with get_db_session_ctx() as session:
        for client in clients:
            client_record = ClientRecordInsert(
                id=uuid.UUID(client.get("id")),
                api_key=client.get("api_key"),
                client_type=ClientType.WEB_APP.value,
                require_jwt=client.get("require_jwt"),
                is_active=True,
                require_external_id=True,
                owner_email=client.get("owner_email"),
                client_name=client.get("client_name"),
                redirect_uri=client.get("redirect_uri"),
            )
            try:
                await insert_client_record(session=session, record=client_record)
            except ClientRecordAlreadyExistsError as e:
                log.info(f"{e}, skipping.")


USER_CLIENT_TYPES = (ClientType.USER_CLI, ClientType.SERVICE_ACCOUNT)


def _parse_user_client_type(client: dict) -> ClientType:
    """Returns the ClientType of a preconfigured user client.
    Defaults to USER_CLI when unset; shuts down on a value that is not a user client type."""
    raw = client.get("client_type", ClientType.USER_CLI.value)
    try:
        client_type = ClientType(raw)
    except ValueError:
        client_type = None
    if client_type not in USER_CLIENT_TYPES:
        log.error(
            f"Invalid client_type '{raw}' for user client '{client.get('client_name')}' in "
            f"'configure_init_clients.json'. Expected one of: "
            f"{', '.join(t.value for t in USER_CLIENT_TYPES)}. Shutting down ..."
        )
        raise SystemExit(1)
    return client_type


# TODO: Rework create_preconfigured_user_clients()


async def create_preconfigured_user_clients() -> None:
    """Loads the configure_init_clients.json file and adds all preconfigured user clients to the database.
    Will force a shutdown if the file is missing."""

    data = _load_preconfigured_data(filename="configure_init_clients.json")
    clients = data.get("users")
    if clients is None:
        clients = []
    num_clients = len(clients)
    if num_clients == 0:
        log.error(
            "ENV: CREATE_PRECONFIGURED_USER_CLIENTS is enabled, but 'configure_init_clients.json' > 'users' is empty. "
            "Shutting down ..."
        )
        raise SystemExit(1)

    client_types = [_parse_user_client_type(client) for client in clients]

    for client, client_type in zip(clients, client_types, strict=True):
        async with get_db_session_ctx() as session:
            c_exists = (
                await session.scalars(
                    select(ClientSchema).where(
                        ClientSchema.id == uuid.UUID(client.get("client_id"))
                    )
                )
            ).all()

            if len(c_exists) > 0:
                log.info(
                    f"Client '{client.get('client_name')}' already exists, skipping client creation."
                )

            else:
                nc = ClientSchema(
                    id=uuid.UUID(client.get("client_id")),
                    api_key_hash=get_hash_sha256(client.get("api_key")),
                    client_type=client_type.value,
                    require_jwt=client.get("require_jwt"),
                    is_active=True,
                    require_external_id=True,
                    encrypted_owner_email=encrypt(client.get("owner_email")),
                    encrypted_client_name=encrypt(client.get("client_name")),
                    encrypted_redirect_uri=None,
                    blind_index_client_name=get_hash_sha256(client.get("client_name")),
                    blind_index_owner_email=get_hash_sha256(client.get("owner_email")),
                )

                session.add(nc)
                log.info(
                    f"Added Client '{client.get('client_name')}' to the database ..."
                )

            p_exists = (
                await session.scalars(
                    select(PersonsT).where(
                        PersonsT.id == uuid.UUID(client.get("person_id"))
                    )
                )
            ).all()

            if len(p_exists) > 0:
                log.info(
                    f"User with Client ID '{client.get('client_id')}' already exists, skipping person and user generation ..."
                )

            else:
                np = PersonsT(
                    id=uuid.UUID(client.get("person_id")),
                    encrypted_email=encrypt(client.get("owner_email")),
                    encrypted_first_name=encrypt(client.get("first_name")),
                    encrypted_last_name=encrypt(client.get("last_name")),
                    blind_index_email=get_hash_sha256(client.get("owner_email")),
                )

                session.add(np)

                nu = UsersT(
                    person_id=uuid.UUID(client.get("person_id")),
                    api_key_id=uuid.UUID(client.get("client_id")),
                    external_id=None,
                    login_provider=None,
                )

                session.add(nu)
                log.info(f"Created new user for Client '{client.get('client_id')}' ...")

            await session.flush()

            user_id = await session.scalar(
                select(UsersT.id).where(
                    UsersT.api_key_id == uuid.UUID(client.get("client_id"))
                )
            )

            log.info(
                f"User ID is '{user_id}' for Client '{client.get('client_id')}' ..."
            )

            api_keys = client.get("keys")
            if api_keys == []:
                log.info(
                    f"No user keys configured for user with Client ID '{client.get('client_id')}', skipping key creation ..."
                )

            else:
                for key, value in api_keys.items():
                    provider_id = await session.scalar(
                        select(ProviderSchema.id).where(ProviderSchema.name == key)
                    )

                    k_exists = (
                        await session.scalars(
                            select(UserKeysT).where(
                                UserKeysT.provider_id == provider_id,
                                UserKeysT.user_id == user_id,
                            )
                        )
                    ).all()

                    if len(k_exists) > 0:
                        log.info(
                            f"Key '{key}' already exists for user '{user_id}', skipping key creation ..."
                        )
                        continue

                    else:
                        nk = UserKeysT(
                            user_id=user_id,
                            provider_id=provider_id,
                            encrypted_api_key=encrypt(value),
                            api_key_short=value[:10],
                        )

                    session.add(nk)
                    log.info(f"'{key}' added for user '{user_id}' ...")

    log.info("DONE: All user Clients configured.")


async def create_preconfigured_models() -> None:
    """Loads init_provider_models.json and allows every listed model on its Provider.

    The file is structured as {expertise: {provider_name: {model_id: {"name": ...}}}}.
    Providers must already exist (see create_preconfigured_providers); models of unknown
    Providers or unknown expertise are skipped with a warning. Existing Provider models
    are left untouched, so a model that was disabled stays disabled."""

    data = _load_preconfigured_data(filename="init_provider_models.json")
    if not data:
        log.error(
            "'init_provider_models.json' is empty or missing - no models will be configured."
        )
        return
    async with get_db_session_ctx() as session:
        provider_ids: dict[str, uuid.UUID | None] = {}
        for expertise, providers in data.items():
            if expertise not in ModelType:
                if providers:
                    log.warning(
                        f"Unknown expertise '{expertise}', skipping its models..."
                    )
                continue
            for provider_name, models in providers.items():
                if provider_name not in provider_ids:
                    try:
                        provider = await get_provider_record_by_name(
                            name=provider_name, session=session
                        )
                        provider_ids[provider_name] = provider.id
                    except ProviderNotFoundError as e:
                        log.warning(f"{e} Skipping its models...")
                        provider_ids[provider_name] = None
                provider_id = provider_ids[provider_name]
                if provider_id is None:
                    continue
                for model_id, model in models.items():
                    try:
                        await insert_provider_model(
                            session=session,
                            provider_id=provider_id,
                            expertise=expertise,
                            model_id=model_id,
                            name=model.get("name") or model_id,
                        )
                    except ProviderModelExistsError as e:
                        log.info(f"{e}, skipping.")


async def create_preconfigured_mcps() -> None:
    """Adds all preconfigured mcps to the MCPSchema table."""

    data = _load_preconfigured_data(filename="configure_init_mcps.json")
    if not data:
        log.error(
            "'configure_init_mcps.json' is empty or missing - no MCPs will be configured."
        )
        return
    async with get_db_session_ctx() as session:
        for mcp_config in data:
            try:
                mcp_record = MCPRecord(
                    name=mcp_config.get("name"),
                    url=mcp_config.get("url"),
                    transport=mcp_config.get("transport"),
                )
                await insert_mcp_record(session, mcp_record)
            except MCPNameConflictError as e:
                log.info(f"{e}, skipping.")


async def create_preconfigured_model_sampling() -> None:
    """Adds all preconfigured model sampling parameters to the ModelSamplingT table.
    Only new (model, provider, parameter) combinations are added, existing entries are left untouched."""

    data = _load_preconfigured_data(filename="configure_model_sampling.json")
    if not data:
        log.error(
            "'configure_model_sampling.json' is empty or missing - no model sampling parameters will be configured."
        )
        return
    async with get_db_session_ctx() as session:
        for provider, models in data.items():
            for model in models:
                for parameter, supported in model.get("capabilities", {}).items():
                    try:
                        await insert_model_sampling_record(
                            session=session,
                            name=model.get("name"),
                            provider=provider,
                            parameter=parameter,
                            supported=supported,
                        )
                    except ModelSamplingAlreadyExistsError as e:
                        log.info(f"{e}, skipping.")
