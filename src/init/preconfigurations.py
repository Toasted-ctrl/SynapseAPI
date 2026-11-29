import json
import os
import uuid

from sqlalchemy import select

from core.logging import get_logger
from database.mcps import MCPNameConflictError, MCPRecord, insert_mcp_record
from database.models import (
    ModelAlreadyExistsError,
    ModelSamplingAlreadyExistsError,
    insert_model_sampling_record,
    insert_model_with_expertise,
)
from database.providers import ProviderExistsError, insert_provider_record
from database.schemas.clients import ClientsT
from database.schemas.persons_users import PersonsT, UsersT
from database.schemas.providers import ProvidersT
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
    """Loads the configure_init_providers.json file and adds all preconfigured providers to the database."""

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
            try:
                await insert_provider_record(
                    session=session,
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


# TODO: Rework create_preconfigured_application_clients()


async def create_preconfigured_application_clients() -> None:
    """Loads the configure_init_clients.json file and adds all preconfigured application clients to the database.
    Will force a shutdown if the file is missing."""

    data = _load_preconfigured_data(filename="configure_init_clients.json")
    clients = data.get("applications")
    if clients is None:
        clients = []
    num_clients = len(clients)
    if num_clients == 0:
        log.error(
            "ENV: CREATE_PRECONFIGURED_CLIENTS is enabled, but 'configure_init_clients.json' > 'applications' is empty. "
            "Shutting down ..."
        )
        raise SystemExit(1)

    for client in clients:
        async with get_db_session_ctx() as session:
            exists = (
                await session.scalars(
                    select(ClientsT).where(ClientsT.id == client.get("id"))
                )
            ).all()

            if len(exists) > 0:
                log.info(
                    f"Client '{client.get('client_name')}' already exists, skipping ..."
                )
                continue

            nc = ClientsT(
                id=uuid.UUID(client.get("id")),
                api_key_hash=get_hash_sha256(client.get("api_key")),
                key_type="Application",
                require_jwt=client.get("require_jwt"),
                is_active=True,
                require_external_id=True,
                encrypted_owner_email=encrypt(client.get("owner_email")),
                encrypted_hmac_secret=encrypt(client.get("hmac")),
                encrypted_client_name=encrypt(client.get("client_name")),
                encrypted_redirect_uri=encrypt(client.get("redirect_uri")),
                blind_index_client_name=get_hash_sha256(client.get("client_name")),
                blind_index_owner_email=get_hash_sha256(client.get("owner_email")),
            )

            session.add(nc)
            log.info(f"Added Client '{client.get('client_name')}' to the database ...")

    log.info("DONE: All application Clients configured.")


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

    for client in clients:
        async with get_db_session_ctx() as session:
            c_exists = (
                await session.scalars(
                    select(ClientsT).where(
                        ClientsT.id == uuid.UUID(client.get("client_id"))
                    )
                )
            ).all()

            if len(c_exists) > 0:
                log.info(
                    f"Client '{client.get('client_name')}' already exists, skipping client creation."
                )

            else:
                nc = ClientsT(
                    id=uuid.UUID(client.get("client_id")),
                    api_key_hash=get_hash_sha256(client.get("api_key")),
                    key_type="User",
                    require_jwt=client.get("require_jwt"),
                    is_active=True,
                    require_external_id=True,
                    encrypted_owner_email=encrypt(client.get("owner_email")),
                    encrypted_hmac_secret=encrypt(client.get("hmac")),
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
                        select(ProvidersT.id).where(ProvidersT.name == key)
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
    """Adds all preconfigured models to the ModelsT table based on their respective expertise."""

    data = _load_preconfigured_data(filename="configure_model_types.json")
    if not data:
        log.error(
            "'configure_model_types.json' is empty or missing - no models will be configured."
        )
        return
    async with get_db_session_ctx() as session:
        for expertise, models in data.items():
            if not models:
                continue
            for model in models:
                try:
                    await insert_model_with_expertise(session, model, expertise)
                    log.info(f"Model '{model}' with expertise '{expertise}' added.")
                except ModelAlreadyExistsError as e:
                    log.info(f"{e}, skipping.")


async def create_preconfigured_mcps() -> None:
    """Adds all preconfigured mcps to the MCPsT table."""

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
                        log.info(
                            f"Adding sampling parameter '{parameter}' for model '{model.get('name')}' ({provider}) to ModelSamplingT."
                        )
                    except ModelSamplingAlreadyExistsError as e:
                        log.info(f"{e}, skipping.")
