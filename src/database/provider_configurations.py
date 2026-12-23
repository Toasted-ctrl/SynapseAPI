"""Provider configurations backed by Provider-level API keys.

Combines every Provider record with its unexpired Provider key (see
database.provider_keys).
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from providers.dataclasses import LangChainCon

from .schemas.provider_keys import ProviderKeySchema
from .schemas.provider_records import ProviderSchema

log = get_logger()


@dataclass(frozen=True)
class ProviderKeyConfiguration:
    """A Provider record combined with its unexpired Provider key, if any.

    Attributes:
        id: The Provider ID
        name: The Provider name, e.g. "Anthropic"
        base_url: The base URL of the Provider's API
        langchain_con: The LangChain connection type to use
        internal: Whether the Provider is internal (True) or external (False)
        requires_api_key: Whether the Provider needs an API key
        use_responses_api: Whether ChatOpenAI should use the Responses API
        api_key_configured: True if the Provider requires an API key and has an
            unexpired one
        encrypted_api_key: The encrypted API key, None if no unexpired key
        api_key_short: First 10 characters of the API key, None if no unexpired key
        api_key_id: ID of the key in provider_keys, None if no unexpired key
        api_key_expiry_date: When the key expires (naive UTC), None if no
            unexpired key
    """

    id: UUID
    name: str
    base_url: str
    langchain_con: LangChainCon
    internal: bool
    requires_api_key: bool
    api_key_configured: bool
    use_responses_api: bool = False
    encrypted_api_key: str | None = None
    api_key_short: str | None = None
    api_key_id: UUID | None = None
    api_key_expiry_date: datetime | None = None


class ProviderKeyRegistry:
    """Registry of ProviderKeyConfigurations, accessible by Provider name."""

    def __init__(self, providers: list[ProviderKeyConfiguration]):
        self._providers: dict[str, ProviderKeyConfiguration] = {
            p.name: p for p in providers
        }

    def __getattr__(self, name: str) -> ProviderKeyConfiguration:
        try:
            return self._providers[name]
        except KeyError:
            raise AttributeError(f"No provider named '{name}'") from None

    def __getitem__(self, name: str) -> ProviderKeyConfiguration:
        return self._providers[name]

    def __contains__(self, name: str) -> bool:
        return name in self._providers

    def __iter__(self) -> Iterator[ProviderKeyConfiguration]:
        return iter(self._providers.values())

    def __len__(self) -> int:
        return len(self._providers)

    @property
    def names(self) -> list[str]:
        """Returns a list of all Provider names."""
        return list(self._providers.keys())

    @property
    def not_configured(self) -> list[str]:
        """Returns the names of Providers that require an API key but have no
        unexpired one."""
        return [
            name
            for name, p in self._providers.items()
            if p.requires_api_key and not p.api_key_configured
        ]

    def __repr__(self) -> str:
        return f"ProviderKeyRegistry({self.names})"


async def select_all_provider_configurations(
    session: AsyncSession,
    include_inactive: bool = False,
) -> ProviderKeyRegistry:
    """Fetches every active Provider record joined with its unexpired Provider key.

    Providers without an unexpired key are still included, with all api_key_*
    fields set to None. The expiry filter sits in the join condition (not a
    WHERE clause) so the outer join keeps those Providers.

    Inactive Providers are left out unless include_inactive is True. Pass it where a
    disabled Provider must stay reachable: Admin endpoints, and backend-only uses
    such as the vector store's embedding Provider.

    Inserting a key refuses a second unexpired key for the same Provider, but if
    several exist anyway, the one expiring last is used.

    Args:
        session: The async database session
        include_inactive: Also include Providers whose is_active is False

    Returns:
        A ProviderKeyRegistry with one ProviderKeyConfiguration per Provider
    """
    now = datetime.now(UTC).replace(tzinfo=None)
    stmt = (
        select(
            ProviderSchema.id,
            ProviderSchema.name,
            ProviderSchema.base_url,
            ProviderSchema.langchain_con,
            ProviderSchema.internal,
            ProviderSchema.requires_api_key,
            ProviderSchema.use_responses_api,
            ProviderKeySchema.id.label("api_key_id"),
            ProviderKeySchema.encrypted_api_key,
            ProviderKeySchema.api_key_short,
            ProviderKeySchema.expires_at,
        )
        .outerjoin(
            ProviderKeySchema,
            and_(
                ProviderKeySchema.provider_id == ProviderSchema.id,
                ProviderKeySchema.expires_at > now,
            ),
        )
        .order_by(ProviderSchema.name, ProviderKeySchema.expires_at.desc())
    )
    if not include_inactive:
        stmt = stmt.where(ProviderSchema.is_active)
    rows = (await session.execute(stmt)).all()

    configs: dict[UUID, ProviderKeyConfiguration] = {}
    for r in rows:
        if r.id in configs:
            log.warning(
                f"Provider '{r.name}' has multiple unexpired keys; "
                f"ignoring key {r.api_key_id}."
            )
            continue
        configs[r.id] = ProviderKeyConfiguration(
            id=r.id,
            name=r.name,
            base_url=r.base_url,
            langchain_con=LangChainCon(r.langchain_con),
            internal=r.internal,
            requires_api_key=r.requires_api_key,
            api_key_configured=r.requires_api_key and r.api_key_id is not None,
            use_responses_api=r.use_responses_api,
            encrypted_api_key=r.encrypted_api_key,
            api_key_short=r.api_key_short,
            api_key_id=r.api_key_id,
            api_key_expiry_date=r.expires_at,
        )
    return ProviderKeyRegistry(providers=list(configs.values()))
