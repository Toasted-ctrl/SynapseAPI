# Contributing to SynapseAPI

> [!NOTE]
> This document was last reviewed on 2026-12-28.

PRs are welcome! This guide covers what to check before opening one and the conventions the codebase follows.

For security issues, please see [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Before opening a PR
Make sure the tests pass, the code is linted and formatted with [ruff](https://docs.astral.sh/ruff/), and it type-checks with [mypy](https://mypy.readthedocs.io/):

```bash
uv sync --group dev
uv run pytest
uv run ruff check --fix .   # lint and auto-fix what it can
uv run ruff format .        # format code
uv run mypy src             # type-check
```

Ruff and mypy are both configured in `pyproject.toml`. Please fix any remaining `ruff check` errors by hand before opening the PR.

> [!IMPORTANT]
> We need help reviewing that our tests actually test the right thing — not just that they pass. If you read through a test and something looks off (asserting the wrong behavior, missing edge cases, mocking too much so the test proves nothing), please open an issue or PR. Fresh eyes on test semantics catch gaps that green checkmarks hide.

`mypy src` currently passes with no errors, so please keep it that way. mypy runs with the Pydantic plugin, so it checks the fields and types of the API models too. Add type hints to new functions, including return types. Use `# type: ignore[<code>]` only as a last resort, and always with the specific error code.

## API model naming
Request and response bodies are Pydantic models in each router's `models.py` (e.g. `src/api/v1/playground/models.py`). Name them after the resource, with a suffix that says which way the data flows:

| Suffix   | Used for                         | Example                    |
|----------|----------------------------------|----------------------------|
| `Base`   | Fields shared by Create and Read | `AgentConfigurationBase`   |
| `Create` | Request body sent by the client  | `AgentConfigurationCreate` |
| `Read`   | Response body returned by the API | `AgentConfigurationRead`  |

Rules of thumb:

- **Server-assigned fields (ids, timestamps, flags) only go on `Read`.** A `Create` model must not accept an `id`, and on a `Read` model the `id` is required, not optional.
- **When a resource has both a request and a response model, put the shared fields in a `Base`** and have `Create` and `Read` inherit from it. Endpoints that only return data (e.g. `StatusRead`, `ProvidersRead`) need just the `Read` model.
- **`Create` is also used for update bodies** (`PUT`), unless an update needs different fields, such as all-optional ones. In that case, add an `Update` model.
- **Use suffixes, not prefixes.** Write `AgentConfigurationRead`, not `ResponseAgentConfiguration` or `AgentConfigurationResponse`. Avoid the older `Payload`/`Response` naming.

```python
class AgentConfigurationBase(BaseModel):
    name: str
    ...


class AgentConfigurationCreate(AgentConfigurationBase):
    """Request body for creating or updating an Agent. The server assigns the id."""


class AgentConfigurationRead(AgentConfigurationBase):
    """An Agent as returned by the API."""

    id: Annotated[UUID, Field(description="ID of the Agent.")]
```

Set the `Read` model as the route's `response_model` so the OpenAPI docs at `/docs` show the right schema.

## API endpoints
Endpoints live in `src/api/v1/`, in a package per resource, e.g. `src/api/v1/admin/provider_keys/`. They're registered automatically: every module with a module-level `router` is included (see `src/api/__init__.py`).

- **Put each endpoint in its own file,** named `v1_<verb>_<resource>.py` after what it does, e.g. `v1_add_provider_key.py` or `v1_rotate_provider_key.py`. The package's request and response models go in its `models.py`. Helpers shared by its endpoints go in an [internal module](#internal-modules), e.g. `_provider_lookup.py`.
- **Name the request body parameter `payload`,** whatever its model is:

```python
async def admin_add_provider_key(
    payload: ProviderKeyCreate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> ProviderKeyRead:
```

`payload` is only the parameter name: the models themselves still use the suffixes from [API model naming](#api-model-naming), not a `Payload` prefix.

Some older files still hold several endpoints, such as `admin/tools/v1_mcps.py`. New endpoints should get their own file. Please split older files when you're working in that code anyway.

## Database function naming
Functions in `src/database/` that query the database start with the SQL statement they run:

| Prefix    | Used for                     | Example                               |
|-----------|------------------------------|---------------------------------------|
| `select_` | Reading rows                 | `select_model_pricing_by_model_uuid`  |
| `insert_` | Adding rows                  | `insert_message_run_usage`            |
| `update_` | Changing existing rows       | `update_mcp_record`                   |
| `delete_` | Removing rows                | `delete_provider_record_by_id`        |

Rules of thumb:

- **Use `select_`, not `get_`, `list_` or `fetch_`.** `get_` is easy to confuse with FastAPI route handlers such as `get_my_spend`, and the SQL verb says exactly what the function does to the database.
- **Add `_by_<column>` when the function looks rows up by a specific column,** e.g. `select_message_thread_by_thread_id`. Leave it off when the function returns every row, as in `select_mcp_records`.
- **Name the function after what the caller gets back.** `select_exchange_rate` returns a rate, so it is a `select_`, even though it fetches and stores today's rate first if it is missing.
- **Private helpers follow the same scheme** with a leading underscore, e.g. `_select_latest_rate`.

Some older functions still use `get_`, `list_`, `create_`, `store_` or `post_`. New functions should follow the scheme above. Please rename older ones when you're working in that code anyway.

## Internal modules
A module whose name starts with an underscore is internal to its package: only modules in the same package, and their tests, should import it. Use this for shared helpers that support the package but aren't part of what it offers to the rest of the code.

In `src/database/`, that gives three kinds of modules:

| Kind                | Example                       | Imported from outside `database/`? |
|---------------------|-------------------------------|------------------------------------|
| Database operations | `user.py`, `agent.py`         | Yes                                |
| Session setup       | `session.py`                  | Yes                                |
| Internal helpers    | `_audit.py`, `_integrity.py`  | No                                 |

`session.py` has no underscore because the rest of the code gets its database sessions from it.

## Module layout
Python modules in `src/` are laid out in this order, so you know where to look for each part:

1. **Imports**
2. **Module-level setup and constants,** such as `log = get_logger()`, `router = APIRouter()` and constants like `USER_DOCUMENTS_NAME_SCOPE_USER_UQ`
3. **Exceptions**
4. **Data classes:** dataclasses, enums and Pydantic models
5. **Private helpers,** with a leading underscore
6. **Public functions,** including route handlers

Constants go straight after the imports, not further down. They are the first thing a reader looks for, and classes defined below them can use them.

The one exception is an object created from a class in the same module, such as `config = Config()` in `src/core/config.py`. It goes directly after that class, because it can't be created before the class exists.

```python
from dataclasses import dataclass
from uuid import UUID

from core.logging import get_logger

log = get_logger()

USER_DOCUMENTS_NAME_SCOPE_USER_UQ = "uq_user_documents_name_scope_user"


class UserDocumentConflictError(Exception):
    """Raised when a document with the same name and scope already exists for a User."""


@dataclass(frozen=True)
class UserDocumentRecord:
    document_id: UUID
    document_name: str


def _is_skill_scope(scope: str) -> bool: ...


async def insert_user_document(...) -> UUID: ...
```

Some older modules don't follow this order yet. Please reorder them when you're working in that code anyway.

## Error and log messages
**Raised errors don't end with a period.** Error messages often get wrapped in other text, such as `f"{e}, please contact your administrator"` or a log line, so a trailing period ends up in the middle of a sentence. This also applies to the `detail` of an `HTTPException`.

**Log messages end with a period.** A log line is a complete message on its own. Use `...` instead for a step that is still in progress, such as `"Receiving Callback from Google's OAuth service..."`.

```python
raise ProviderNotFoundError(f"Provider '{name}' does not exist")

log.info("Required tables created or already exist.")

try:
    ...
except ProviderNotFoundError as e:
    log.warning(f"Skipping sync: {e}.")
```

Some older messages don't follow this yet. Please fix them when you're working in that code anyway.
