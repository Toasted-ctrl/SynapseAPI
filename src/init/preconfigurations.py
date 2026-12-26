import json
import os
import uuid
from decimal import Decimal

from sqlalchemy import select

from core.config import config
from core.logging import get_logger
from core.model_types import ModelType
from database.client import (
    ClientConflictError,
    ClientRecordInsert,
    ClientType,
    insert_client_record,
)
from database.mcp_servers import (
    MCPNameConflictError,
    MCPServerRecord,
    insert_mcp_record,
)
from database.model_sampling import (
    ModelSamplingRecordConflictError,
    insert_model_sampling_value_by_model_uuid,
)
from database.provider_model_pricing import (
    ModelPricingConflictError,
    insert_model_pricing_by_model_uuid,
)
from database.provider_models import (
    ProviderModelConflictError,
    insert_provider_model,
)
from database.provider_records import (
    ProviderConflictError,
    ProviderNotFoundError,
    insert_provider_record,
    select_provider_record_by_name,
)
from database.schemas.clients import ClientSchema
from database.schemas.provider_models import ProviderModelSchema
from database.schemas.user_person import PersonSchema, UserSchema
from database.session import get_db_session_ctx
from database.vector_store import (
    VectorStoreAlreadyExistsError,
    VectorStoreCollectionAlreadyExistsError,
    insert_vector_store_collection_record,
    insert_vector_store_settings_record,
)
from security.encryption import encrypt
from security.hash import get_hash_sha256
from security.hmac import hash_hmac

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
                # Savepoint so an existing Provider doesn't abort the rest.
                async with session.begin_nested():
                    await insert_provider_record(
                        session=session,
                        id=provider_id,
                        name=name,
                        langchain_con=provider.get("langchain_con"),
                        base_url=provider.get("base_url"),
                        internal=provider.get("internal"),
                        requires_api_key=provider.get("requires_api_key"),
                        use_responses_api=provider.get("use_responses_api", False),
                        is_active=provider.get("is_active", True),
                        host=provider.get("host"),
                        mac_address=provider.get("mac_address"),
                    )
            except ProviderConflictError as e:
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
                # Savepoint so an existing collection doesn't abort the rest.
                async with session.begin_nested():
                    await insert_vector_store_collection_record(
                        session=session,
                        name=col.get("name"),
                        vector_store_id=uuid.UUID(col.get("vector_store_id")),
                        embedding_provider=col.get("embedding_provider"),
                        embedding_model=col.get("embedding_model"),
                        embedding_dimensions=col.get("embedding_dimensions"),
                        embedding_encrypted_api_key=encrypt(col.get("api_key")),
                        scope=col.get("scope"),
                        id=uuid.UUID(col.get("id")),
                        required_metadata=col.get("required_metadata"),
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
                # Savepoint so an existing Client doesn't abort the rest.
                async with session.begin_nested():
                    await insert_client_record(session=session, record=client_record)
            except ClientConflictError as e:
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

            person_id = uuid.UUID(client.get("person_id"))
            client_id = uuid.UUID(client.get("client_id"))

            # A Person may own multiple Clients, so Person and User existence are checked separately.
            p_exists = await session.scalar(
                select(PersonSchema.id).where(PersonSchema.id == person_id)
            )

            if p_exists:
                log.info(
                    f"Person '{person_id}' already exists, skipping person creation ..."
                )

            else:
                np = PersonSchema(
                    id=person_id,
                    encrypted_email=encrypt(client.get("owner_email")),
                    encrypted_first_name=encrypt(client.get("first_name")),
                    encrypted_last_name=encrypt(client.get("last_name")),
                    blind_index_email=hash_hmac(
                        content=client.get("owner_email"),
                        key=config.BLIND_INDEX_HMAC_KEY,
                    ),
                )

                session.add(np)
                log.info(f"Created new Person '{person_id}' ...")

            u_exists = await session.scalar(
                select(UserSchema.id).where(
                    UserSchema.person_id == person_id,
                    UserSchema.client_id == client_id,
                )
            )

            if u_exists:
                log.info(
                    f"User for Person '{person_id}' and Client '{client_id}' already exists, skipping user creation ..."
                )

            else:
                nu = UserSchema(
                    person_id=person_id,
                    client_id=client_id,
                    external_id=None,
                    login_provider=None,
                )

                session.add(nu)
                log.info(f"Created new User for Client '{client_id}' ...")

    log.info("DONE: All user Clients configured.")


async def create_preconfigured_models() -> None:
    """Loads init_provider_models.json and allows every listed model on its Provider.

    The file is structured as
    {expertise: {provider_name: {model_id: {"id": ..., "name": ..., "is_active": ...}}}}.
    All model fields are optional: id is generated when missing, name falls back to the
    model_id and is_active defaults to true.
    Providers must already exist (see create_preconfigured_providers); models of unknown
    Providers or unknown expertise are skipped with a warning. Existing Provider models
    are left untouched, so a model that was disabled stays disabled. Models with an
    invalid id are skipped with a warning."""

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
                        provider = await select_provider_record_by_name(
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
                        record_id = (
                            uuid.UUID(str(model["id"])) if model.get("id") else None
                        )
                    except ValueError:
                        log.warning(
                            f"Invalid id '{model['id']}' for model '{model_id}' of "
                            f"Provider '{provider_name}', skipping."
                        )
                        continue
                    try:
                        # Savepoint so an existing model doesn't abort the rest.
                        async with session.begin_nested():
                            await insert_provider_model(
                                session=session,
                                provider_id=provider_id,
                                expertise=expertise,
                                model_id=model_id,
                                name=model.get("name") or model_id,
                                is_active=model.get("is_active", True),
                                id=record_id,
                            )
                    except ProviderModelConflictError as e:
                        log.info(f"{e}, skipping.")


def _existing_model_uuid(
    model: dict, label: str, existing_ids: set[uuid.UUID], purpose: str
) -> uuid.UUID | None:
    """Resolve a preconfigured model's "id" to the UUID of an existing provider model.

    Args:
        model: The model's entry from init_provider_models.json.
        label: Human-readable model description used in log messages.
        existing_ids: UUIDs of all rows currently in provider_models.
        purpose: What is being configured for the model (e.g. "pricing"), used in
            log messages.

    Returns:
        The model's UUID, or None (with a warning logged) if the id is missing,
        invalid, or not present in provider_models.
    """
    try:
        record_id = uuid.UUID(str(model.get("id")))
    except ValueError:
        log.warning(
            f"Invalid or missing id '{model.get('id')}' for {label}, "
            f"skipping its {purpose}."
        )
        return None
    if record_id not in existing_ids:
        log.warning(
            f"No provider model with id '{record_id}' ({label}), skipping its {purpose}."
        )
        return None
    return record_id


def _price(value: float | int | str | None) -> Decimal | None:
    """Converts a per-million-token price from JSON to Decimal. Goes through str()
    so a JSON 0.3 becomes Decimal("0.3"), not the float's binary approximation."""
    return None if value is None else Decimal(str(value))


async def create_preconfigured_model_pricing() -> None:
    """Loads init_provider_models.json and inserts the pricing of every listed model.

    Pricing is read from each model's optional "pricing" object
    ({"currency": ..., "input": ..., "cached_input": ..., "output": ...}, prices per 1M tokens)
    and stored against the model's "id". Must run after create_preconfigured_models.
    Models without pricing are skipped. Models without a valid id, without a currency or
    whose id does not exist in provider_models are skipped with a warning. Existing pricing
    is left untouched."""

    data = _load_preconfigured_data(filename="init_provider_models.json")
    if not data:
        log.error(
            "'init_provider_models.json' is empty or missing - no model pricing will be configured."
        )
        return
    async with get_db_session_ctx() as session:
        existing_ids = set(await session.scalars(select(ProviderModelSchema.id)))
        for providers in data.values():
            for provider_name, models in providers.items():
                for model_id, model in models.items():
                    pricing = model.get("pricing")
                    if not pricing:
                        continue
                    label = f"model '{model_id}' of Provider '{provider_name}'"
                    record_id = _existing_model_uuid(
                        model, label, existing_ids, "pricing"
                    )
                    if record_id is None:
                        continue
                    currency = pricing.get("currency")
                    if not currency:
                        log.warning(f"Pricing of {label} has no currency, skipping.")
                        continue
                    try:
                        # Savepoint so existing pricing doesn't abort the rest.
                        async with session.begin_nested():
                            await insert_model_pricing_by_model_uuid(
                                model_uuid=record_id,
                                session=session,
                                currency_code=currency,
                                input_m_tok=_price(pricing.get("input")),
                                cache_read_m_tok=_price(pricing.get("cached_input")),
                                output_m_tok=_price(pricing.get("output")),
                            )
                    except ModelPricingConflictError as e:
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
                mcp_record = MCPServerRecord(
                    name=mcp_config.get("name"),
                    url=mcp_config.get("url"),
                    transport=mcp_config.get("transport"),
                )
                await insert_mcp_record(session, mcp_record)
            except MCPNameConflictError as e:
                log.info(f"{e}, skipping.")


async def create_preconfigured_model_sampling() -> None:
    """Loads init_provider_models.json and inserts the sampling parameters of every model.

    Sampling is read from each model's optional "sampling" object
    ({"supported": [...], "not_supported": [...]}, lists of parameter names such as
    "temperature") and stored against the model's "id": names in "supported" are
    inserted with is_supported=True, names in "not_supported" with is_supported=False.
    Must run after create_preconfigured_models.

    Models without sampling are skipped. Models without a valid id or whose id does not
    exist in provider_models are skipped with a warning. A parameter listed as both
    supported and not supported is ambiguous and skipped with a warning. Existing
    sampling values are left untouched."""

    data = _load_preconfigured_data(filename="init_provider_models.json")
    if not data:
        log.error(
            "'init_provider_models.json' is empty or missing - no model sampling parameters will be configured."
        )
        return
    async with get_db_session_ctx() as session:
        existing_ids = set(await session.scalars(select(ProviderModelSchema.id)))
        for providers in data.values():
            for provider_name, models in providers.items():
                for model_id, model in models.items():
                    sampling = model.get("sampling")
                    if not sampling:
                        continue
                    label = f"model '{model_id}' of Provider '{provider_name}'"
                    record_id = _existing_model_uuid(
                        model, label, existing_ids, "sampling parameters"
                    )
                    if record_id is None:
                        continue
                    supported = sampling.get("supported") or []
                    not_supported = sampling.get("not_supported") or []
                    ambiguous = set(supported) & set(not_supported)
                    if ambiguous:
                        log.warning(
                            f"Sampling parameters {sorted(ambiguous)} of {label} are "
                            "listed as both supported and not supported, skipping them."
                        )
                    values = [(name, True) for name in supported] + [
                        (name, False) for name in not_supported
                    ]
                    for name, is_supported in values:
                        if name in ambiguous:
                            continue
                        try:
                            # Savepoint so an existing value doesn't abort the rest.
                            async with session.begin_nested():
                                await insert_model_sampling_value_by_model_uuid(
                                    model_id=record_id,
                                    session=session,
                                    name=name,
                                    is_supported=is_supported,
                                )
                        except ModelSamplingRecordConflictError as e:
                            log.info(f"{e}, skipping.")
