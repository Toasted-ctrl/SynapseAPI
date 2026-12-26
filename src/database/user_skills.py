import json
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from security.encryption import decrypt, encrypt
from vs.delete_document import delete_document_from_qdrant_by_user_document_id
from vs.get_vs import get_vector_store
from vs.save_docs import VectorStoreScope, save_docs

from .provider_configurations import (
    ProviderKeyConfiguration,
    ProviderKeyRegistry,
    select_all_provider_configurations,
)
from .schemas.user_skills import UserSkillSchema
from .user_documents import insert_user_document, update_user_document_name
from .vector_store import VectorStoreConfig, select_vector_store_config_by_scope

log = get_logger()


# Fields to encrypt for user skills
ENCRYPTED_FIELDS = {"description", "skill_text", "parameters_schema"}


class UserSkillNotFoundError(Exception):
    """Raised when a skill does not exist or is not owned by the User."""

    def __init__(self, user_id: UUID, skill_id: UUID):
        self.user_id = user_id
        self.skill_id = skill_id
        super().__init__(f"Skill with ID {skill_id} does not exist")


class SkillVectorStoreError(Exception):
    """Raised when a skill's description cannot be saved to the Vector Store.

    The message is returned to API callers, so it leaves out the cause, which is
    logged and chained instead."""

    def __init__(self, skill_id: UUID):
        self.skill_id = skill_id
        super().__init__("Skill could not be saved to the Vector Store")


@dataclass(frozen=True)
class SkillDescription:
    skill_id: UUID
    name: str
    description: str | None
    instructions: str
    parameter_schema: dict | None
    is_encrypted: bool


def _should_encrypt(field_name: str) -> bool:
    """Check if a field should be encrypted."""
    return field_name in ENCRYPTED_FIELDS


def _encrypt_field(data: Any) -> Any:
    """Encrypts a field value.

    For strings: encrypts directly
    For dicts: encrypts as JSON string with __encrypted__ marker
    For None: returns None
    """
    if data is None:
        return None
    if isinstance(data, dict):
        # Encrypt dict as JSON string with marker
        return {"__encrypted__": True, "data": encrypt(json.dumps(data))}
    if isinstance(data, str):
        return encrypt(data)
    # For other types, convert to string first
    return encrypt(str(data))


def _decrypt_field(data: Any, is_encrypted: bool = False) -> Any:
    """Decrypts a field value.

    Args:
        data: The field value to decrypt
        is_encrypted: Whether the data is known to be encrypted

    Returns:
        Decrypted value
    """
    if data is None:
        return None

    # Handle dict with __encrypted__ marker
    if isinstance(data, dict) and data.get("__encrypted__"):
        encrypted_str = data.get("data", "")
        if encrypted_str:
            decrypted_json = decrypt(encrypted_str)
            return json.loads(decrypted_json)
        return {}

    # If is_encrypted flag is True but no marker, try to decrypt as string
    if is_encrypted and isinstance(data, str):
        try:
            return decrypt(data)
        except Exception:
            # If decryption fails, return as-is (might be unencrypted old data)
            return data

    # Not encrypted, return as-is
    return data


def _encrypt_skill_data(
    name: str,
    description: str | None,
    skill_text: str,
    parameters_schema: dict | None,
    is_encrypted: bool = True,
) -> dict[str, Any]:
    """Encrypts skill data for storage.

    Returns a dict with encrypted values for the specified fields.
    """
    result: dict[str, Any] = {}
    if _should_encrypt("description") and is_encrypted:
        result["description"] = _encrypt_field(description)
    else:
        result["description"] = description
    if _should_encrypt("skill_text") and is_encrypted:
        result["skill_text"] = _encrypt_field(skill_text)
    else:
        result["skill_text"] = skill_text
    if _should_encrypt("parameters_schema") and is_encrypted:
        result["parameters_schema"] = _encrypt_field(parameters_schema)
    else:
        result["parameters_schema"] = parameters_schema
    result["name"] = name
    result["is_encrypted"] = is_encrypted
    return result


def _to_skill_description(skill: UserSkillSchema) -> SkillDescription:
    """Converts a row to a SkillDescription, decrypting it if is_encrypted is set."""
    return SkillDescription(
        skill_id=skill.id,
        name=skill.name,
        description=_decrypt_field(skill.description, skill.is_encrypted),
        instructions=_decrypt_field(skill.skill_text, skill.is_encrypted),
        parameter_schema=_decrypt_field(skill.parameters_schema, skill.is_encrypted),
        is_encrypted=skill.is_encrypted,
    )


async def _select_skill_row(
    session: AsyncSession, user_id: UUID, skill_id: UUID
) -> UserSkillSchema:
    """Raises UserSkillNotFoundError if the User has no skill with this ID."""
    skill = (
        await session.execute(
            select(UserSkillSchema).where(
                UserSkillSchema.id == skill_id, UserSkillSchema.user_id == user_id
            )
        )
    ).scalar_one_or_none()
    if not skill:
        log.debug(f"Skill with ID {skill_id} does not exist for User {user_id}.")
        raise UserSkillNotFoundError(user_id=user_id, skill_id=skill_id)
    return skill


async def _save_description_to_vector_store(
    session: AsyncSession,
    user_id: UUID,
    skill_id: UUID,
    name: str,
    description: str,
    scope: str,
) -> tuple[VectorStoreConfig, list[str]]:
    """Saves a skill's description, unencrypted, to the Vector Store for semantic search.

    Returns:
        The Vector Store configuration used, and the IDs of the saved points.

    Raises:
        SkillVectorStoreError: If saving fails for any reason.
    """
    try:
        vscf: VectorStoreConfig = await select_vector_store_config_by_scope(
            session=session, scope=scope
        )
        p_reg: ProviderKeyRegistry = await select_all_provider_configurations(
            session=session, include_inactive=True
        )
        prov: ProviderKeyConfiguration = getattr(p_reg, vscf.embedding_provider)
        vs = await run_in_threadpool(
            get_vector_store,
            vs_collection_name=vscf.vs_collection_name,
            vs_vendor=vscf.vs_vendor,
            vs_port=vscf.vs_port,
            vs_base_url=vscf.vs_base_url,
            vs_encrypted_api_key=vscf.vs_encrypted_api_key,
            embedding_model=vscf.embedding_model,
            embedding_base_url=prov.base_url,
            embedding_encrypted_api_key=vscf.embedding_encrypted_api_key,
            embedding_langchain_con=prov.langchain_con,
            embedding_dimensions=vscf.embedding_dimensions,
        )
        point_ids = await run_in_threadpool(
            save_docs,
            vector_store=vs,
            scope=VectorStoreScope.USER_SKILLS,
            texts=[description],
            metadatas=[
                {
                    "document-name": name,
                    "user-id": str(user_id),
                    "user-document-id": str(skill_id),
                    "scope": scope,
                }
            ],
            required_metadata=vscf.required_metadata,
        )
    except Exception as e:
        log.error(f"Failed to save skill {skill_id} to the Vector Store: {e}.")
        raise SkillVectorStoreError(skill_id=skill_id) from e
    log.debug(f"Saved skill {skill_id} to the Vector Store with IDs: {point_ids}.")
    return vscf, point_ids


async def insert_user_skill(
    session: AsyncSession,
    user_id: UUID,
    name: str,
    description: str,
    skill_text: str,
    scope: str,
    parameters_schema: dict | None = None,
    encrypt: bool = True,
) -> UUID:
    """Creates a user skill record, stores it in the user_skills table, and saves the description to the Vector Store.

    Args:
        session: Async database session
        user_id: The user's UUID
        name: Name of the skill
        description: Description of the skill
        skill_text: The actual skill implementation/content
        scope: The scope (e.g., "user_vs_skills")
        parameters_schema: Optional JSON schema for skill parameters
        encrypt: Whether to encrypt the sensitive fields (default: True)

    Returns:
        The ID of the created UserSkillSchema record

    Raises:
        UserDocumentConflictError: If the User already has a skill with this name.
        SkillVectorStoreError: If the description cannot be saved to the Vector Store.
    """

    # Step 1: Create document record with scope user_vs_skills
    document_id = await insert_user_document(
        session=session, user_id=user_id, name=name, scope="user_vs_skills"
    )

    log.debug(f"Created user document with ID '{document_id}' for skill '{name}'.")

    # Step 2: Encrypt data if requested
    encrypted_data = _encrypt_skill_data(
        name=name,
        description=description,
        skill_text=skill_text,
        parameters_schema=parameters_schema or {},
        is_encrypted=encrypt,
    )

    # Step 3: Create UserSkillSchema entry with encrypted data
    user_skill = UserSkillSchema(
        id=document_id,
        user_id=user_id,
        name=name,
        description=encrypted_data["description"],
        skill_text=encrypted_data["skill_text"],
        parameters_schema=encrypted_data["parameters_schema"],
        is_encrypted=encrypt,
    )

    session.add(user_skill)
    await session.flush()

    skill_id = user_skill.id
    log.debug(
        f"Created UserSkillSchema record with ID '{skill_id}' (encrypted={encrypt})."
    )

    # Step 4: Store description in Vector Store
    # Note: We store the ORIGINAL (unencrypted) description for search purposes
    await _save_description_to_vector_store(
        session=session,
        user_id=user_id,
        skill_id=skill_id,
        name=name,
        description=description,
        scope=scope,
    )

    return skill_id


async def select_user_skill_by_skill_id(
    session: AsyncSession, user_id: UUID, skill_id: UUID
) -> SkillDescription:
    """Fetches a user skill record, and returns it as a SkillDescription object.

    Automatically decrypts fields if the skill is marked as encrypted.

    Raises:
        UserSkillNotFoundError: If the User has no skill with this ID.
    """
    return _to_skill_description(await _select_skill_row(session, user_id, skill_id))


async def update_user_skill_by_skill_id(
    session: AsyncSession,
    user_id: UUID,
    skill_id: UUID,
    name: str | None = None,
    instructions: str | None = None,
    description: str | None = None,
    parameters_schema: dict | None = None,
    scope: str = "user_vs_skills",
) -> SkillDescription:
    """Updates a skill's fields. Data is always encrypted.

    If description is updated, also updates the Vector Store entry for semantic search.

    Args:
        session: Async database session
        user_id: The user's UUID
        skill_id: The skill's UUID
        name: New name (optional)
        instructions: New skill text/instructions (optional)
        description: New description (optional)
        parameters_schema: New parameters schema (optional)
        scope: The scope for Vector Store operations (default: "user_vs_skills")

    Raises:
        UserSkillNotFoundError: If the User has no skill with this ID.
        UserDocumentConflictError: If the User already has another skill with the
            new name.
        SkillVectorStoreError: If the new description cannot be saved to the Vector
            Store. The previous entry is still in place, so roll back the transaction
            to keep the database in line with it.
    """
    skill = await _select_skill_row(session, user_id, skill_id)

    # Track if description is being updated
    description_changed = description is not None

    # Always encrypt all fields - get current values if not provided
    if instructions is None:
        # Decrypt current skill_text first
        current_instructions = _decrypt_field(skill.skill_text, skill.is_encrypted)
        instructions = current_instructions if current_instructions else ""

    if description is None:
        current_description = _decrypt_field(skill.description, skill.is_encrypted)
        description = current_description if current_description else ""
        description_changed = False  # Using existing, not changing

    if name is None:
        # Keep existing name
        name = skill.name
    elif name != skill.name:
        # The skill's document carries the same name, and enforces its uniqueness.
        await update_user_document_name(
            session=session,
            user_id=user_id,
            document_id=skill_id,
            name=name,
            scope=scope,
        )

    if parameters_schema is None:
        current_params = _decrypt_field(skill.parameters_schema, skill.is_encrypted)
        parameters_schema = current_params if current_params else {}

    # Encrypt all fields
    skill.name = name
    skill.description = _encrypt_field(description)
    skill.skill_text = _encrypt_field(instructions)
    skill.parameters_schema = _encrypt_field(parameters_schema)
    skill.is_encrypted = True

    await session.flush()

    if description_changed:
        # Save before deleting, so the skill stays searchable if either step fails.
        vscf, point_ids = await _save_description_to_vector_store(
            session=session,
            user_id=user_id,
            skill_id=skill_id,
            name=name,
            description=description,
            scope=scope,
        )
        try:
            await delete_document_from_qdrant_by_user_document_id(
                user_id=user_id,
                user_document_id=skill_id,
                collection_name=vscf.vs_collection_name,
                url=vscf.vs_base_url,
                port=vscf.vs_port,
                encrypted_api_key=vscf.vs_encrypted_api_key,
                keep_point_ids=point_ids,
            )
        except Exception as e:
            # The new entry is saved, so the update succeeded. The next update of the
            # description removes the leftover entry.
            log.error(
                f"Failed to delete the previous Vector Store entry of skill "
                f"{skill_id}: {e}."
            )

    return _to_skill_description(skill)
