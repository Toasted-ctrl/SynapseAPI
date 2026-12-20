import uuid
from datetime import datetime

from sqlalchemy import UUID, DateTime, ForeignKey, String, UniqueConstraint, func, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.schemas.base import Base


class PersonSchema(Base):
    __tablename__ = "user_persons"
    __table_args__ = (
        # One Person per email address. database.person.insert_person relies on
        # this for ON CONFLICT. Only added when create_all creates the table, so
        # existing tables need the constraint added by hand.
        UniqueConstraint("blind_index_email", name="uq_user_persons_blind_index_email"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, default=lambda: uuid.uuid4()
    )

    encrypted_email: Mapped[str] = mapped_column(String(255), nullable=False)

    encrypted_first_name: Mapped[str] = mapped_column(String(255), nullable=False)

    encrypted_last_name: Mapped[str] = mapped_column(String(255), nullable=False)

    blind_index_email: Mapped[str] = mapped_column(String(255), nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    created_by_role: Mapped[str] = mapped_column(
        String(255), nullable=False, server_default=text("current_user")
    )

    # Relationships
    memberships: Mapped[list[UserSchema]] = relationship(back_populates="person")


class UserSchema(Base):
    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint(
            "person_id",
            "client_id",
            name="uq_users_person_client",
        ),
        # One external account (e.g. a Google sub) maps to at most one User per
        # Client. NULLs are distinct, so Users without an external login (CLI
        # users, service accounts) never collide.
        UniqueConstraint(
            "client_id",
            "login_provider",
            "external_id",
            name="uq_users_client_login",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, default=lambda: uuid.uuid4()
    )

    person_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("user_persons.id"), nullable=False
    )

    client_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("clients.id"), nullable=False
    )

    external_id: Mapped[str | None] = mapped_column(
        # This is where we will map the external id (openid sub) to.
        String(255),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    login_provider: Mapped[str | None] = mapped_column(
        # Required for frontend applications that support external login providers.
        String(50),
        nullable=True,
    )

    created_by_role: Mapped[str] = mapped_column(
        String(255), nullable=False, server_default=text("current_user")
    )

    # Relationships
    person: Mapped[PersonSchema] = relationship(back_populates="memberships")
