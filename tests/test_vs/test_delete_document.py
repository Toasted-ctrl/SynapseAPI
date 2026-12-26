import uuid
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from vs.delete_document import delete_document_from_qdrant_by_user_document_id

pytestmark = pytest.mark.asyncio

COLLECTION = "skills"
USER_ID, DOCUMENT_ID = uuid.uuid4(), uuid.uuid4()
OLD, NEW, OTHER = (str(uuid.uuid4()) for _ in range(3))


@pytest_asyncio.fixture
async def qdrant():
    """In-memory Qdrant with two points of DOCUMENT_ID and one of another document."""
    client = AsyncQdrantClient(":memory:")
    await client.create_collection(
        COLLECTION, vectors_config=VectorParams(size=2, distance=Distance.COSINE)
    )
    await client.upsert(
        COLLECTION,
        points=[
            PointStruct(
                id=point_id,
                vector=[1.0, 0.0],
                payload={
                    "metadata": {
                        "user-id": str(USER_ID),
                        "user-document-id": str(document_id),
                    }
                },
            )
            for point_id, document_id in (
                (OLD, DOCUMENT_ID),
                (NEW, DOCUMENT_ID),
                (OTHER, uuid.uuid4()),
            )
        ],
    )
    close = client.close
    # The function closes its client; keep it open to inspect the result.
    client.close = AsyncMock()
    with patch("vs.delete_document.AsyncQdrantClient", return_value=client):
        yield client
    await close()


@pytest.mark.parametrize(
    ("keep", "remaining"), [(None, {OTHER}), ([NEW], {NEW, OTHER})]
)
async def test_deletes_only_the_documents_points(qdrant, keep, remaining):
    await delete_document_from_qdrant_by_user_document_id(
        user_id=USER_ID,
        user_document_id=DOCUMENT_ID,
        collection_name=COLLECTION,
        url="http://qdrant",
        port=6333,
        encrypted_api_key=None,
        keep_point_ids=keep,
    )

    points, _ = await qdrant.scroll(COLLECTION)
    assert {p.id for p in points} == remaining
