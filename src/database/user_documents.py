from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from database.vector_store import VectorStoreConfig, select_vector_store_config_by_scope
from vs.delete_document import delete_document_from_qdrant_by_user_document_id

from ._integrity import is_unique_violation
from .schemas.user_documents import UserDocumentSchema

log = get_logger()

USER_DOCUMENTS_NAME_SCOPE_USER_UQ = "uq_user_documents_name_scope_user"


class UserDocumentNotFoundError(Exception):
    """Raised when a User document cannot be found."""

    def __init__(self, user_id: UUID, document_id: UUID):
        self.user_id = user_id
        self.document_id = document_id
        super().__init__(
            f"Document with ID {self.document_id} does not exist for User ID {self.user_id}"
        )


class UserDocumentConflictError(Exception):
    """Raised when a document with the same name and scope already exists for a User."""

    def __init__(self, user_id: UUID, scope: str, name: str):
        self.user_id = user_id
        self.scope = scope
        self.name = name
        super().__init__(
            f"Document '{self.name}' with scope '{self.scope}' already exists for User {self.user_id}"
        )


@dataclass(frozen=True)
class UserDocumentRecord:
    """A User document's ID and name."""

    document_id: UUID
    document_name: str


async def insert_user_document(
    session: AsyncSession, user_id: UUID, name: str, scope: str
) -> UUID:
    """Creates a User document record.

    The row is only flushed, not committed; the caller owns the transaction.
    Uniqueness of (name, scope, user_id) is enforced by the database, so there
    is no separate existence check.

    Raises:
        UserDocumentConflictError: If a document with this name and scope
            already exists for the User.
        IntegrityError: Any other integrity violation, re-raised unchanged.
    """
    d = UserDocumentSchema(user_id=user_id, name=name, scope=scope)
    session.add(d)
    try:
        await session.flush()
    except IntegrityError as e:
        if is_unique_violation(e, USER_DOCUMENTS_NAME_SCOPE_USER_UQ):
            raise UserDocumentConflictError(
                user_id=user_id, scope=scope, name=name
            ) from e
        raise
    return d.id


async def update_user_document_name(
    session: AsyncSession, user_id: UUID, document_id: UUID, name: str, scope: str
) -> None:
    """Renames a User document.

    The update is executed but not committed; the caller owns the transaction.
    Uniqueness of (name, scope, user_id) is enforced by the database.

    Raises:
        UserDocumentNotFoundError: If the User has no document with this ID and scope.
        UserDocumentConflictError: If another document with this name and scope
            already exists for the User.
        IntegrityError: Any other integrity violation, re-raised unchanged.
    """
    try:
        updated = (
            await session.execute(
                update(UserDocumentSchema)
                .where(
                    UserDocumentSchema.id == document_id,
                    UserDocumentSchema.user_id == user_id,
                    UserDocumentSchema.scope == scope,
                )
                .values(name=name)
                .returning(UserDocumentSchema.id)
            )
        ).scalar_one_or_none()
    except IntegrityError as e:
        if is_unique_violation(e, USER_DOCUMENTS_NAME_SCOPE_USER_UQ):
            raise UserDocumentConflictError(
                user_id=user_id, scope=scope, name=name
            ) from e
        raise
    if updated is None:
        raise UserDocumentNotFoundError(user_id=user_id, document_id=document_id)
    log.debug(f"Renamed document {document_id} for User {user_id}.")


async def select_user_documents_by_scope(
    session: AsyncSession, user_id: UUID, scope: str
) -> list[UserDocumentRecord]:
    """Returns the ID and name of each of the User's documents in the given scope."""
    rows = (
        await session.execute(
            select(UserDocumentSchema.id, UserDocumentSchema.name).where(
                UserDocumentSchema.user_id == user_id, UserDocumentSchema.scope == scope
            )
        )
    ).all()
    return [UserDocumentRecord(document_id=r.id, document_name=r.name) for r in rows]


async def delete_user_document_by_document_id(
    session: AsyncSession, user_id: UUID, document_id: UUID
) -> UUID | None:
    doc = await session.scalar(
        select(UserDocumentSchema).where(
            UserDocumentSchema.user_id == user_id, UserDocumentSchema.id == document_id
        )
    )
    if doc is None:
        log.debug(f"Document '{document_id}' does not exist for User '{user_id}'")
        raise UserDocumentNotFoundError(user_id=user_id, document_id=document_id)
    docid = doc.id
    scope = doc.scope
    await session.delete(doc)
    await session.flush()

    # TODO: Currently this only supports Qdrant, but we should implement more Vector Stores.

    if scope in ["user_vs_files", "user_vs_memories", "user_vs_skills"]:
        vscf: VectorStoreConfig = await select_vector_store_config_by_scope(
            scope=scope, session=session
        )
        await delete_document_from_qdrant_by_user_document_id(
            user_id=user_id,
            user_document_id=docid,
            collection_name=vscf.vs_collection_name,
            url=vscf.vs_base_url,
            port=vscf.vs_port,
            encrypted_api_key=vscf.vs_encrypted_api_key,
        )
    # A user_vs_skills document's user_skills row is removed by the database
    # (ON DELETE CASCADE on user_skills.id).

    log.debug(f"Removed User document with Document ID '{document_id}' from database.")
    return docid
