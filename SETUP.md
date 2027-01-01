# Setup

> [!NOTE]
> This document was last reviewed on 2026-12-23.

This guide covers setting up, building, and deploying SynapseAPI.

There are two ways to run the application:

- **Local development**, using uv: follow sections 1 to 8.
- **Kubernetes**, using the manifests in `k8s/`: follow sections 1 to 6 to configure the application and initialize its database, then sections 9 and 10 to build and deploy it.

Docker Compose is not supported.

Setup takes several steps, because the application needs a database, a client with an API key, a provider, an admin and a spend limit before it can answer a request. Run all commands from the repository root.

## 1. Prerequisites

You always need:

- Python 3.15
- [uv](https://docs.astral.sh/uv/)
- PostgreSQL
- Redis 6+
- An API key for at least one [supported provider](README.md#supported-llm-providers), or a self-hosted Ollama instance

Optional services:

| Service                          | Needed for                                    |
|----------------------------------|-----------------------------------------------|
| Qdrant                           | Vector search over documents                  |
| Langfuse                         | Tracing                                       |
| Firecrawl MCP server             | Web search                                    |
| Google OAuth client              | User logins for `web_app` clients             |

For Kubernetes you also need:

- A running cluster, and `kubectl` configured to access it
- Docker, to build the image
- A container registry the cluster can pull from
- An NGINX Ingress Controller, to use the included Ingress manifests

## 2. Clone the Repository

```bash
git clone https://github.com/Toasted-ctrl/SynapseAPI.git
cd SynapseAPI
uv sync
```

## 3. Run the Required Services

If you already have these services, skip this section. Otherwise, start them with Docker:

```bash
# PostgreSQL
docker run -d --name synapse-postgres \
  -e POSTGRES_USER=synapse \
  -e POSTGRES_PASSWORD=synapse \
  -e POSTGRES_DB=synapse \
  -p 127.0.0.1:5432:5432 \
  postgres:17

# Redis (a password is required, see section 4)
docker run -d --name synapse-redis \
  -p 127.0.0.1:6379:6379 \
  redis:7 redis-server --requirepass synapse

# Qdrant (optional)
docker run -d --name synapse-qdrant \
  -p 127.0.0.1:6333:6333 \
  qdrant/qdrant
```

These containers use weak passwords and don't persist data outside the container. Use them for local development only.

## 4. Configure the Environment

```bash
cp .env.example .env
```

**Every variable below must have a value**, except the Google ones while Google login is disabled. The application and the init script exit at startup if one is missing or empty, and list the names.

`APP_VERSION` is the exception to that check: without it, the application fails with `A version must be provided for OpenAPI`. Any value works. The container image sets it for you.

This `.env` works with the containers from section 3 once you fill in the four keys:

```dotenv
APP_VERSION=dev

REDIS_USER=default
REDIS_HOSTNAME=localhost
REDIS_PASSWORD=synapse
REDIS_PREFIX=synapse_1
REDIS_PORT=6379

PG_HOSTNAME=localhost
PG_USERNAME=synapse
PG_PASSWORD=synapse
PG_DATABASE=synapse
PG_DIALECT=postgresql
PG_DRIVER=psycopg
PG_PORT=5432

ENCRYPTION_KEY=
CHECKPOINT_ENCRYPTION_KEY=
BLIND_INDEX_KEY=
JWT_SECRET=

LOG_LEVEL=debug
ALLOWED_ORIGINS=[]

ENABLE_GOOGLE_LOGIN=false
COOKIE_SECURE=false
COOKIE_MAX_AGE=86400

LANGFUSE_SECRET_KEY=unused
LANGFUSE_PUBLIC_KEY=unused
LANGFUSE_BASE_URL=http://localhost:3000

WEB_SEARCH_URL=http://localhost:3001/mcp
WEB_SEARCH_TRANSPORT=streamable_http
```

### 4.1 Keys

`ENCRYPTION_KEY` and `CHECKPOINT_ENCRYPTION_KEY` must be Fernet keys. Generate a separate one for each:

```bash
uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

`BLIND_INDEX_KEY` and `JWT_SECRET` can be any long random string. Generate a separate one for each:

```bash
uv run python -c "import secrets; print(secrets.token_urlsafe(48))"
```

| Variable                    | Used for                                                             |
|-----------------------------|----------------------------------------------------------------------|
| `ENCRYPTION_KEY`            | Encrypting provider API keys and personal data in the database       |
| `CHECKPOINT_ENCRYPTION_KEY` | Encrypting stored conversation threads                               |
| `BLIND_INDEX_KEY`           | Looking up encrypted data, such as finding a user by email           |
| `JWT_SECRET`                | Currently unused, but it must have a value                           |

> [!WARNING]
> Back these keys up, and don't change them once the database holds data. Data encrypted with a lost key can't be recovered.

### 4.2 Redis and PostgreSQL

- `REDIS_USER` and `REDIS_PASSWORD` can't be empty, so Redis must have a password. For a Redis without named users, the user is `default`.
- `REDIS_PREFIX` keeps cache keys apart when several deployments share one Redis.
- PostgreSQL must listen on port 5432. `PG_PORT` is not applied to the connection that stores conversation threads.

### 4.3 Logging and CORS

- `LOG_LEVEL` is `debug`, `info`, `warn` or `error`.
- `ALLOWED_ORIGINS` is a JSON list of the browser origins that may call the API, for example `["https://app.example.com"]`. Use `[]` if no browser app calls it.

### 4.4 Langfuse and Web Search

Both are optional, but their variables are not. If you don't use them, keep the placeholder values above: the application starts, but traces are not recorded and the web search tool doesn't work.

`WEB_SEARCH_URL` is the URL of a Firecrawl MCP server. `WEB_SEARCH_TRANSPORT` is `streamable_http`, `sse` or `websocket`.

### 4.5 Google Login and Cookies

Google login is only needed for `web_app` clients. To use it, set `ENABLE_GOOGLE_LOGIN=true` and fill in:

```dotenv
GOOGLE_CLIENT_ID=
GOOGLE_REDIRECT_URI=
GOOGLE_AUTH_URL=
GOOGLE_HMAC=
GOOGLE_TOKEN_URL=
GOOGLE_CLIENT_SECRET=
```

Set `COOKIE_SECURE=true` when the API is served over HTTPS. Browsers then only send the login cookie over HTTPS, so keep it `false` for local development over HTTP. `COOKIE_MAX_AGE` is in seconds.

## 5. Configure the Initial Data

The init script reads five JSON files from `src/init/`. **All five must exist**, or it stops. They are gitignored, because they contain secrets.

| File                                 | Contents                      | If you don't need it          |
|--------------------------------------|-------------------------------|-------------------------------|
| `configure_init_clients.json`        | Clients and their API keys    | Required, at least one user   |
| `configure_init_providers.json`      | LLM providers                 | Required, at least one provider to run inference |
| `configure_init_vs.json`             | Vector stores                 | `[]`                          |
| `configure_init_vs_collections.json` | Vector store collections      | `[]`                          |
| `configure_init_mcps.json`           | MCP servers                   | `[]`                          |

Create the optional three as empty lists. You can fill them in and run the script again later:

```bash
echo '[]' > src/init/configure_init_vs.json
echo '[]' > src/init/configure_init_vs_collections.json
echo '[]' > src/init/configure_init_mcps.json
```

Every `id`, `client_id` and `person_id` below must be a UUID. Generate a new one for each:

```bash
uv run python -c "import uuid; print(uuid.uuid4())"
```

### 5.1 Clients

Create `src/init/configure_init_clients.json`:

```json
{
    "users": [
        {
            "client_id": "<uuid>",
            "person_id": "<uuid>",
            "client_type": "user_cli",
            "client_name": "my-cli",
            "api_key": "<long random string>",
            "first_name": "Ada",
            "last_name": "Lovelace",
            "owner_email": "ada@example.com",
            "require_jwt": false
        }
    ]
}
```

You choose the `api_key`. Only its hash is stored, so save it somewhere safe. The command for `BLIND_INDEX_KEY` in section 4.1 generates a suitable one.

`client_type` is one of:

| `client_type`     | Use for                                                       |
|-------------------|---------------------------------------------------------------|
| `user_cli`        | A person calling the API directly (default if omitted)        |
| `service_account` | An automated integration, such as a scheduler                 |

To add a web app, add an `applications` list next to `users`. These become `web_app` clients, whose users log in with Google (section 4.5):

```json
"applications": [
    {
        "id": "<uuid>",
        "client_name": "my-web-app",
        "api_key": "<long random string>",
        "owner_email": "ada@example.com",
        "redirect_uri": "https://app.example.com",
        "require_jwt": true
    }
]
```

### 5.2 Providers

Create `src/init/configure_init_providers.json`:

```json
{
    "providers": [
        {
            "id": "<uuid>",
            "name": "Anthropic",
            "langchain_con": "ChatAnthropic",
            "base_url": "https://api.anthropic.com",
            "internal": false,
            "requires_api_key": true
        }
    ]
}
```

- `name` must match the provider's name in `src/init/init_provider_models.json` exactly, including capitals. The models, prices and sampling parameters in that file are only added for providers that match.
- `langchain_con` is `ChatAnthropic`, `ChatOpenAI`, `ChatGoogleGenerativeAI` or `ChatOllama`. Use `ChatOpenAI` for providers with an OpenAI-compatible API.
- `use_responses_api` (default `false`) sends `ChatOpenAI` requests to the Responses API. Only set it for providers that support it.
- For a self-hosted Ollama, set `internal` to `true` and `requires_api_key` to `false`. It has no preconfigured models, so an admin has to add them (`POST /api/v1/admin/models`).

Provider API keys don't go in this file. You add them through the API in section 8.

### 5.3 Vector Stores and MCP Servers (optional)

Use the `_example.json` files in `src/init/` as a starting point. Keep in mind:

- **Vector store `base_url`:** include the scheme, for example `http://localhost` for the container from section 3. Without it, the connection uses HTTPS. `api_key` can't be empty, but a local Qdrant accepts any value.
- **Collections:** `scope` must be unique for each collection. `vector_store_id` must match an `id` in `configure_init_vs.json`.
- **Qdrant:** the application doesn't create collections. Create each one in Qdrant yourself, with the same name and dimensions.

## 6. Initialize the Database

```bash
uv run src/init.py
```

This creates the tables and adds the data from section 5. It's safe to run again: existing records are skipped, not updated.

Expect many warnings about skipped models: one for each model of a provider you didn't configure. The errors about empty vector store, collection and MCP files are also harmless if you left those as `[]`. The script succeeded if it ends with `DONE: FINISHED INITIALIZATION!`.

To skip a step, set its `CREATE_...` constant at the top of `src/init.py` to `False`. The JSON file for a skipped step isn't needed.

## 7. Run the Application

```bash
uv run src/main.py
```

In another terminal, check that it is running:

```bash
curl http://localhost:8000/api/v1/status
```

Interactive API documentation is at <http://localhost:8000/docs>.

## 8. Add an Admin, a Provider Key and a Spend Limit

Provider API keys are added by an admin, and the first admin has to be added in the database. This makes the user of your client from section 5.1 an admin:

```bash
docker exec -i synapse-postgres psql -U synapse -d synapse <<'SQL'
INSERT INTO administrators (user_id, is_super_admin)
SELECT id, false FROM users WHERE client_id = '<client_id from section 5.1>';
SQL
```

It should print `INSERT 0 1`. If PostgreSQL runs elsewhere, run the same SQL with your own client.

Then add the provider's API key. `provider_id` is the `id` from section 5.2:

```bash
curl -X POST http://localhost:8000/api/v1/admin/provider-keys \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <your client api_key>" \
  -d '{
        "provider_id": "<provider id>",
        "api_key": "<provider API key>",
        "expiry_days": 90
      }'
```

`expiry_days` can be 1 to 365 (default 30). After that, the application stops using the key and an admin has to add a new one. To replace a key before it expires, send `api_key` and `expiry_days` with `PUT` to `/api/v1/admin/provider-keys/rotate/<provider id>`: the old key stops working the moment the new one is stored. To stop using a provider's key without adding a new one, send `{"provider_id": "<provider id>"}` to `/api/v1/admin/provider-keys/deactivate`. Ollama doesn't need this step.

New users have a spend limit of USD 0, so every prompt is refused until an admin sets one. Look up your `user_id`:

```bash
curl http://localhost:8000/api/v1/user/me -H "X-API-Key: <your client api_key>"
```

Then set a monthly limit in USD:

```bash
curl -X PATCH http://localhost:8000/api/v1/admin/users/<user_id>/privileges \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <your client api_key>" \
  -d '{ "spend_limit": { "spend_limit_usd": 10 } }'
```

To allow unlimited spend, send `{ "spend_limit": { "has_limit": false } }` instead. The same request changes an existing limit. To also give the user transcription access, add `"transcription": { "has_access": true }`. `GET` on the same path shows the user's current privileges.

List the models you can use:

```bash
curl http://localhost:8000/api/v1/providers/models -H "X-API-Key: <your client api_key>"
```

You can now send a prompt, see the [usage example](README.md#usage-example).

## 9. Build the Image

The repository includes build.sh for building the application container image.

To see the available options:

```bash
./build.sh --help
```
The script creates both a versioned image and a latest tag.

For example:

```
registry.example.com:5000/synapse-api:0.1.1
registry.example.com:5000/synapse-api:latest
```

Pushing requires a container registry. Pass it with `--registry`:

```bash
./build.sh --patch --push --registry registry.example.com:5000
```

Or set the `REGISTRY` environment variable:

```bash
export REGISTRY=registry.example.com:5000
./build.sh --patch --push
```

If both are set, `--registry` takes precedence. No registry is needed to build without pushing.

## 10. Kubernetes Deployment

The manifests in `k8s/` deploy the application to the `synapse-api` namespace.

### 10.1 Prepare the Manifests

Create your own copies of the example files. The copies are gitignored:

```bash
cp k8s/deployment.yaml.example k8s/deployment.yaml
cp k8s/secrets.yaml.example k8s/secrets.yaml
```

| File                            | What to change                                                    |
|---------------------------------|-------------------------------------------------------------------|
| `deployment.yaml`               | The image repository                                              |
| `secrets.yaml`                  | All values, see section 4                                         |
| `configmap.yaml`                | `COOKIE_SECURE`, `ENABLE_GOOGLE_LOGIN` and log level, if needed   |
| `ingress.yaml`                  | The internal hostname                                             |
| `pv.yaml`                       | The host path, if needed                                          |
| `ingress-external.yaml.example` | Optional, see section 10.4                                        |

`namespace.yaml`, `pvc.yaml` and `service.yaml` work as they are.

### 10.2 Prepare the Cluster

**Database:** the image doesn't initialize the database when it starts. Do that once from your own machine (sections 4 to 6), with `.env` pointing at the production database. The encryption and blind index keys in `.env` must be the same as in `secrets.yaml`, or the application can't read the data.

**Storage:** `pv.yaml` uses a `hostPath` volume, which is a folder on the node. Create it on every node that can run the application, writable by user 1000:

```bash
sudo mkdir -p /mnt/data/synapse-api
sudo chown 1000:1000 /mnt/data/synapse-api
```

**Namespace and registry login:** the Deployment pulls its image using a secret named `registry-credentials`:

```bash
kubectl apply -f k8s/namespace.yaml
kubectl create secret docker-registry registry-credentials \
  --namespace synapse-api \
  --docker-server=registry.example.com:5000 \
  --docker-username=<username> \
  --docker-password=<password>
```

If your registry doesn't need a login, remove `imagePullSecrets` from `deployment.yaml` instead.

### 10.3 Deploy the Application

```bash
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/secrets.yaml
kubectl apply -f k8s/pv.yaml
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/ingress.yaml
```

Wait for the rollout to finish, then check the Pods:

```bash
kubectl rollout status deployment/synapse-api -n synapse-api
kubectl get pods -n synapse-api
```

Then add an admin, a provider key and a spend limit as in section 8, using your own database and hostname.

After changing `configmap.yaml` or `secrets.yaml`, apply the file and restart the Pods:

```bash
kubectl rollout restart deployment/synapse-api -n synapse-api
```

### 10.4 Public HTTPS Access (optional)

This requires [cert-manager](https://cert-manager.io/) with a ClusterIssuer (`letsencrypt-prod` in the example), and a public DNS record for the hostname.

```bash
cp k8s/ingress-external.yaml.example k8s/ingress-external.yaml
```

Set your own hostname (in both places) and issuer, then apply it and wait for the certificate:

```bash
kubectl apply -f k8s/ingress-external.yaml
kubectl get certificate -n synapse-api
```
