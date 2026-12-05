# Import every model so it registers on Base.metadata.
# Any import of database.schemas.* (e.g. Base in create_tables) runs this first.

# TODO: Rework every "<SchemaName>T" to be "<SchemaName>Schema".

from .administrators import AdministratorSchema
from .agent_configurations import AgentConfigurationSchema
from .agent_sharing import AgentSharingSchema
from .base import Base
from .clients import ClientsT
from .documents_user import DocumentsUsersT
from .mcp import MCPsT
from .message_threads import MessageThreadsT
from .model_sampling import ModelSamplingT
from .models import ModelsT
from .persons_users import PersonsT, UsersT
from .providers import ProvidersT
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
    "ClientsT",  # TODO: Requires rework
    "DocumentsUsersT",  # TODO: Requires rework
    "MCPsT",  # TODO: Requires rework
    "MessageThreadsT",  # TODO: Requires rework
    "ModelSamplingT",  # TODO: Requires rework
    "ModelsT",  # TODO: Requires rework
    "PersonsT",  # TODO: Requires rework
    "ProvidersT",  # TODO: Requires rework
    "SessionsT",  # TODO: Requires rework
    "UserKeysT",  # TODO: Requires rework
    "UserSkillsT",  # TODO: Requires rework
    "VectorStoreSettingsT",  # TODO: Requires rework
    "VectorStoreCollectionT",  # TODO: Requires rework
    "UsersT",  # TODO: Requires rework
]
