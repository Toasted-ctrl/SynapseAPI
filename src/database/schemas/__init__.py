# Import every model so it registers on Base.metadata.
# Any import of database.schemas.* (e.g. Base in create_tables) runs this first.

# TODO: Rework every "<SchemaName>T" to be "<SchemaName>Schema".

from .administrators import AdministratorSchema
from .agent_configurations import AgentConfigurationSchema
from .agent_sharing import AgentSharingSchema
from .base import Base
from .clients import ClientSchema
from .documents_user import DocumentsUsersT
from .mcps import MCPSchema
from .message_run_content import MessageRunContentSchema
from .message_run_usage import MessageRunUsageSchema
from .message_threads import MessageThreadSchema
from .models import ProviderModelSchema
from .persons_users import PersonsT, UsersT
from .provider_models_pricing import ProviderModelPricingSchema
from .provider_models_sampling import ProviderModelSamplingSchema
from .providers import ProviderSchema
from .user_keys import UserKeysT
from .user_sessions import SessionsT
from .user_skills import UserSkillsT
from .vector_store import VectorStoreSettingsT
from .vector_store_collections import VectorStoreCollectionT

__all__ = [
    "AdministratorSchema",
    "AgentConfigurationSchema",
    "AgentSharingSchema",
    "Base",
    "ProviderModelSchema",
    "ProviderModelPricingSchema",
    "ProviderModelSamplingSchema",
    "ProviderSchema",
    "ClientSchema",
    "DocumentsUsersT",  # TODO: Requires rework
    "MCPSchema",
    "MessageRunContentSchema",
    "MessageRunUsageSchema",
    "MessageThreadSchema",
    "PersonsT",  # TODO: Requires rework
    "SessionsT",  # TODO: Requires rework
    "UserKeysT",  # TODO: Requires rework
    "UserSkillsT",  # TODO: Requires rework
    "VectorStoreSettingsT",  # TODO: Requires rework
    "VectorStoreCollectionT",  # TODO: Requires rework
    "UsersT",  # TODO: Requires rework
]
