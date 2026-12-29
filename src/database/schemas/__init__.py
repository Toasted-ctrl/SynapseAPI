# Import every model so it registers on Base.metadata.
# Any import of database.schemas.* (e.g. Base in create_tables) runs this first.

from .administrators import AdministratorSchema
from .agent_configurations import AgentConfigurationSchema
from .agent_sharing import AgentSharingSchema
from .base import Base
from .clients import ClientSchema
from .currency_exchange_rates import CurrencyExchangeRateSchema
from .mcp_access import MCPAccessSchema
from .mcp_servers import MCPServerSchema
from .message_run_content import MessageRunContentSchema
from .message_run_usage import MessageRunUsageSchema
from .message_threads import MessageThreadSchema
from .provider_keys import ProviderKeySchema
from .provider_models import ProviderModelSchema
from .provider_models_pricing import ProviderModelPricingSchema
from .provider_models_sampling import ProviderModelSamplingSchema
from .provider_records import ProviderSchema
from .transcription_access import TranscriptionAccessSchema
from .transcription_records import TranscriptionRecordSchema
from .transcription_usage import TranscriptionUsageSchema
from .user_documents import UserDocumentSchema
from .user_person import PersonSchema, UserSchema
from .user_sessions import UserSessionSchema
from .user_skills import UserSkillSchema
from .user_spend_limit import UserSpendLimitSchema
from .vector_store import VectorStoreSchema
from .vector_store_collections import VectorStoreCollectionSchema

__all__ = [
    "AdministratorSchema",
    "AgentConfigurationSchema",
    "AgentSharingSchema",
    "Base",
    "ClientSchema",
    "CurrencyExchangeRateSchema",
    "MCPAccessSchema",
    "MCPServerSchema",
    "MessageRunContentSchema",
    "MessageRunUsageSchema",
    "MessageThreadSchema",
    "PersonSchema",
    "ProviderKeySchema",
    "ProviderModelPricingSchema",
    "ProviderModelSamplingSchema",
    "ProviderModelSchema",
    "ProviderSchema",
    "TranscriptionAccessSchema",
    "TranscriptionRecordSchema",
    "TranscriptionUsageSchema",
    "UserDocumentSchema",
    "UserSchema",
    "UserSessionSchema",
    "UserSkillSchema",
    "UserSpendLimitSchema",
    "VectorStoreCollectionSchema",
    "VectorStoreSchema",
]
