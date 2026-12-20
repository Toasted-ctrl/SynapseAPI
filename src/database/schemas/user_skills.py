import uuid
from datetime import datetime

from sqlalchemy import (
    JSON,
    UUID,
    Boolean,
    DateTime,
    ForeignKey,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from database.schemas.base import Base


class UserSkillSchema(Base):
    __tablename__ = "user_skills"

    # A skill shares its ID with its user_documents row; deleting the document
    # deletes the skill.
    id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("user_documents.id", ondelete="CASCADE"), primary_key=True
    )

    user_id: Mapped[uuid.UUID] = mapped_column(UUID, nullable=False, index=True)

    name: Mapped[str] = mapped_column(String(255), nullable=False)

    description: Mapped[str] = mapped_column(Text, nullable=True)

    skill_text: Mapped[str] = mapped_column(Text, nullable=False)

    parameters_schema: Mapped[dict] = mapped_column(JSON, nullable=True)

    is_encrypted: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    created_by_role: Mapped[str] = mapped_column(
        String(255), nullable=False, server_default=text("current_user")
    )
