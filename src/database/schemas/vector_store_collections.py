import uuid
from datetime import datetime

from sqlalchemy import (
    ARRAY,
    UUID,
    DateTime,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class VectorStoreCollectionSchema(Base):
    __tablename__ = "vector_store_collections"
    __table_args__ = (
        UniqueConstraint("name", name="uq_vector_store_collections_name"),
        # A scope is resolved to exactly one collection, see
        # database.vector_store.select_vector_store_config_by_scope.
        UniqueConstraint("scope", name="uq_vector_store_collections_scope"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, default=lambda: uuid.uuid4()
    )

    name: Mapped[str] = mapped_column(String(255), nullable=False)

    vector_store_id: Mapped[uuid.UUID] = mapped_column(
        UUID,
        ForeignKey("vector_store_settings.id", ondelete="CASCADE"),
        nullable=False,
    )

    # The embedding model that turns this collection's documents into vectors.
    embedding_provider: Mapped[str] = mapped_column(String(255), nullable=False)

    embedding_model: Mapped[str] = mapped_column(String(50), nullable=False)

    embedding_dimensions: Mapped[int] = mapped_column(Integer, nullable=False)

    embedding_encrypted_api_key: Mapped[str] = mapped_column(
        String(255), nullable=False
    )

    scope: Mapped[str] = mapped_column(String(30), nullable=False)

    # Metadata keys every document stored in this collection must have, e.g.
    # "user-id" or "scope".
    required_metadata: Mapped[list[str]] = mapped_column(
        ARRAY(String), nullable=False, default=list
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    created_by_role: Mapped[str] = mapped_column(
        String(100), nullable=False, server_default=text("current_user")
    )
