import uuid

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, HasIdCondition, MatchValue

from core.logging import get_logger
from security.encryption import decrypt

log = get_logger()


async def delete_document_from_qdrant_by_user_document_id(
    user_id: uuid.UUID,
    user_document_id: uuid.UUID,
    collection_name: str,
    url: str,
    port: int | None,
    encrypted_api_key: str | None,
    keep_point_ids: list[str] | None = None,
) -> None:
    """Deletes all points of a User document from a Qdrant collection.

    Args:
        user_id: The User the document belongs to.
        user_document_id: The document whose points are deleted.
        collection_name: The Qdrant collection to delete from.
        url: The URL of the Qdrant server.
        port: The port of the Qdrant server.
        encrypted_api_key: The encrypted API key of the Qdrant server, if any.
        keep_point_ids: IDs of points to leave in place. Pass the IDs of newly saved
            points to only remove a document's previous version.
    """
    qdrant = AsyncQdrantClient(
        url=url,
        api_key=decrypt(encrypted_api_key) if encrypted_api_key else None,
        port=port,
    )

    try:
        result = await qdrant.delete(
            collection_name=collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="metadata.user-document-id",
                        match=MatchValue(value=str(user_document_id)),
                    ),
                    FieldCondition(
                        key="metadata.user-id", match=MatchValue(value=str(user_id))
                    ),
                ],
                must_not=[HasIdCondition(has_id=list(keep_point_ids))]
                if keep_point_ids
                else None,
            ),
            wait=True,
        )
        log.debug(result)
    finally:
        await qdrant.close()
