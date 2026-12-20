from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authenticate_user
from database.session import get_db_session
from database.user import UserIdentity
from database.user_documents import (
    UserDocumentNotFoundError,
    delete_user_document_by_document_id,
    select_user_documents_by_scope,
)

from .models import Document, DocumentDeleteRead, DocumentsRead

router = APIRouter()


@router.get(
    "/documents",
    tags=["Documents"],
    description="Retrieve a list of stored documents by scope.",
    response_model=DocumentsRead,
)
async def get_documents(
    scope: str,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentsRead:
    if scope in ["user_vs_files", "user_vs_memories", "user_vs_skills"]:
        return DocumentsRead(
            documents_scope=scope,
            documents=[
                Document(id=d.document_id, name=d.document_name)
                for d in await select_user_documents_by_scope(
                    session=session, user_id=user.user_id, scope=scope
                )
            ],
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unsupported scope: '{scope}'",
        )


@router.delete(
    "/documents",
    tags=["Documents"],
    description="Delete a document by document_id.",
    response_model=DocumentDeleteRead,
)
async def delete_document(
    document_id: UUID,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentDeleteRead:
    try:
        docid = await delete_user_document_by_document_id(
            session=session, user_id=user.user_id, document_id=document_id
        )
    except UserDocumentNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Failed to delete document: {e!s}",
        ) from e
    return DocumentDeleteRead(id=docid, is_deleted=True)
