# Import every model so it registers on Base.metadata.
# Any import of database.schemas.* (e.g. Base in create_tables) runs this first.

# TODO: Rework every "<SchemaName>T" to be "<SchemaName>Schema".

from .administrators import AdministratorSchema
from .agent_configurations import AgentConfigurationSchema
from .agent_sharing import AgentSharingSchema
from .base import Base
from .clients import ClientSchema
from .currency_exchange_rates import CurrencyExchangeRateSchema
from .documents_user import DocumentsUsersT
from .mcp_access import MCPAccessSchema
from .mcp_servers import MCPServerSchema
from .message_run_content import MessageRunContentSchema
from .message_run_usage import MessageRunUsageSchema
from .message_threads import MessageThreadSchema
from .persons_users import PersonsT, UsersT
from .provider_keys import ProviderKeySchema
from .provider_models import ProviderModelSchema
from .provider_models_pricing import ProviderModelPricingSchema
from .provider_models_sampling import ProviderModelSamplingSchema
from .provider_records import ProviderSchema
from .user_sessions import SessionsT
from .user_skills import UserSkillsT
from .user_spend_limit import UserSpendLimitSchema
from .vector_store import VectorStoreSettingsT
from .vector_store_collections import VectorStoreCollectionT

__all__ = [
    "AdministratorSchema",
    "AgentConfigurationSchema",
    "AgentSharingSchema",
    "Base",
    "ProviderKeySchema",
    "ProviderModelSchema",
    "ProviderModelPricingSchema",
    "ProviderModelSamplingSchema",
    "ProviderSchema",
    "ClientSchema",
    "CurrencyExchangeRateSchema",
    "DocumentsUsersT",  # TODO: Requires rework
    "MCPAccessSchema",
    "MCPServerSchema",
    "MessageRunContentSchema",
    "MessageRunUsageSchema",
    "MessageThreadSchema",
    "PersonsT",  # TODO: Requires rework
    "SessionsT",  # TODO: Requires rework
    "UserSkillsT",  # TODO: Requires rework
    "UserSpendLimitSchema",
    "VectorStoreSettingsT",  # TODO: Requires rework
    "VectorStoreCollectionT",  # TODO: Requires rework
    "UsersT",  # TODO: Requires rework
]
