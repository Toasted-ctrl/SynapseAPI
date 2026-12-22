from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authenticate_user
from core.logging import get_logger
from database.provider_configurations import (
    ProviderKeyConfiguration,
    ProviderKeyRegistry,
    select_all_provider_configurations,
)
from database.session import get_db_session
from database.user import UserIdentity
from database.user_documents import UserDocumentConflictError, insert_user_document
from database.vector_store import VectorStoreConfig, select_vector_store_config_by_scope
from vs.get_vs import get_vector_store
from vs.save_docs import VectorStoreScope, save_docs
from vs.search import search_docs_similarity

from .models import (
    VectorStoreDocumentsCreate,
    VectorStoreDocumentsRead,
    VectorStoreSearchCreate,
)

router = APIRouter()


log = get_logger()


@router.post(
    path="/documents/vector-store/add",
    tags=["Documents / Vector Store"],
    description="Store (a) document(s) in the specified Vector Store based on scope.",
    response_model=VectorStoreDocumentsRead,
)
async def store_semantic_document(
    payload: VectorStoreDocumentsCreate,
    scope: str,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> VectorStoreDocumentsRead:

    if scope not in (VectorStoreScope.USER_FILES, VectorStoreScope.USER_MEMORIES):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown scope: {scope}"
        )

    udids = []
    try:
        for metadata in payload.metadatas:
            udids.append(
                await insert_user_document(
                    session=session,
                    user_id=user.user_id,
                    name=metadata.document_name,
                    scope=scope,
                )
            )
    except UserDocumentConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e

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

    metadatas = []
    for metadata, udid in zip(payload.metadatas, udids):
        meta_dict = metadata.model_dump()
        if "scope" in vscf.required_metadata:
            meta_dict["scope"] = scope
        if "user-id" in vscf.required_metadata:
            meta_dict["user-id"] = user.user_id
        if "user-document-id" in vscf.required_metadata:
            meta_dict["user-document-id"] = udid

        # NOTE: Changing keys to use dashes, required for Qdrant.
        meta_dict = {key.replace("_", "-"): value for key, value in meta_dict.items()}
        metadatas.append(meta_dict)

    doc_ids = await run_in_threadpool(
        save_docs,
        vector_store=vs,
        scope=VectorStoreScope(scope),
        texts=payload.texts,
        metadatas=metadatas,
        required_metadata=vscf.required_metadata,
    )

    return VectorStoreDocumentsRead(added_documents=[did for did in doc_ids])


@router.post(
    path="/documents/vector-store/search",
    tags=["Documents / Vector Store"],
    description="Search (a) document(s) in the specified Vector Store scope.",
)
async def search_document(
    scope: str,
    payload: VectorStoreSearchCreate,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
):

    vscf: VectorStoreConfig = await select_vector_store_config_by_scope(
        scope=scope, session=session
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

    results = await run_in_threadpool(
        search_docs_similarity,
        vector_store=vs,
        query=payload.query,
        filter={"user-id": user.user_id},
    )

    return {"query_results": results}
