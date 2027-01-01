# SynapseAPI

![Python](https://img.shields.io/badge/python-3.15-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![Langfuse](https://img.shields.io/badge/Langfuse-5B2EFF?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-DC382D?logo=redis&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-D6405B?logo=qdrant&logoColor=white)
![Firecrawl](https://img.shields.io/badge/Firecrawl-FF6B35?style=flat&logoColor=white)
![Kubernetes](https://img.shields.io/badge/kubernetes-v1.36-blue?logo=kubernetes&logoColor=white)
![Keel](https://img.shields.io/badge/Keel-1b1f23?logo=keel.sh&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)


> One self-hostable API for many LLM providers, with agents, memory, RAG and tools built in.

> [!NOTE]
> This document was last reviewed on 2026-12-29.

SynapseAPI is a lightweight gateway that sits between your apps and the LLM providers you use. Your apps talk to a single, unified API, and SynapseAPI handles the rest: authentication, provider keys, agents, tool use, and retrieval over your own documents. It is designed to run comfortably on low-end, self-hosted hardware.

*Why "Synapse"? A synapse is where signals pass from one neuron to the next. SynapseAPI is the point where your apps connect to many models.*

## Features

**Authentication**

Every client authenticates with an API key. There are three client types:
- `web_app`: a frontend app serving many users. Users log in with Google OAuth2 and are identified by a server-side session, which ends when they log out.
- `user_cli`: a single person calling the API directly, for example from scripts or a CLI. No login required.
- `service_account`: an automated integration, such as a scheduler, that acts as its own user. No login required.

**Inference**
- Chat (regular and streaming) through a single API, regardless of provider, following the [Open Responses](https://www.openresponses.org) standard.
- Decisions from a stored decision agent, by passing its `agent_id` and a state (currently Melious only).
- Transcription of uploaded audio files (up to 5 MB) with OpenAI's `gpt-transcribe`, for users who have been given transcription access.
- Provider API keys are configured once by an admin and shared by all users, so users don't need keys of their own.
- Local Ollama instances can be added as a provider.
- OpenAI models that use the Responses API are called with `store: false`, so OpenAI doesn't keep the conversations. SynapseAPI stores them in your own database instead.

**Usage & Cost Tracking**
- Token usage (input, cached input and output) is recorded for every conversation run (streamed and non-streamed) and every decision.
- Every transcription records the audio's duration and its cost, priced per minute of audio.
- Each run's cost is calculated from per-model pricing (price per 1M tokens), which is preconfigured for the supported models.
- Costs are recorded in USD. For models priced in another currency (e.g. EUR), the cost is converted using that day's exchange rate from [Frankfurter](https://frankfurter.dev), which publishes the European Central Bank's reference rates.
- The exchange rate is fetched on the first run of the day that needs it and stored in the database, so later runs that day reuse it. If the fetch fails, the most recent stored rate is used and the next run tries again.
- Each run records the currency its model was priced in and the exchange rate used, so its cost can be traced back.
- Transcription costs count towards a user's spend limit, alongside token costs.
- Users can see their own spend (in USD), token usage and transcription duration for the current or previous month, along with their spend limit.
- Translation is not tracked, as it currently runs only on self-hosted Ollama.

**Agents**
- Create, update and delete reusable agents with their own model, sampling parameters, system prompt and tools.
- Create, update and delete decision agents that answer a set of choice, score and noul questions about a given state, using System One models.
- Talk to a stored conversational agent by passing `agent/<agent-id>` as the model, or use a model directly with your own choice of tools.
- Responses are stored (unless `store` is `false`), so a conversation can be continued later from any response.

**Knowledge & Memory**
- Upload your own files, skills and memories.
- Vector search over your documents, backed by Qdrant.

**Tools**
- MCP server support.
- Web search through Firecrawl.

**Administration**
- Admins can register and remove models for each expertise (chat completion, translation, vector embedding, System One) through the API.
- Admins can list, register, update (including enable/disable) and remove MCP servers.
- Admins can list, grant and revoke users' access to MCP servers.
- Admins can list, register, update and remove providers, including internal ones such as self-hosted Ollama instances. An update can change a provider's base URL, switch it to the Responses API, or enable/disable it. Disabled providers are hidden from users and can't be used for inference.
- Admins can see which providers have an unexpired API key and add a key to a provider. Keys are stored encrypted and are never returned by the API.
- Admins can look up users by email, and view or change all of a user's privileges in one request: transcription access and spend limit in USD (including disabling the limit).
- Admins can see spend (in USD), token usage and transcription duration per model for the current or previous month, for a single user (along with their spend limit) or across all users.
- Changes to providers, models, model pricing, sampling parameters, MCP servers, user spend limits and transcription access are audit-logged: the database records when each change was made, which database role made it and which admin made it.

## Supported LLM Providers
Every provider listed here has been tested and verified with a personally obtained API key.

- Anthropic
- Fireworks AI
- Google (AI Studio)
- Grok / xAI
- Lyceum Technology
- Melious
- MiniMax
- Mistral
- Ollama (self-hosted, no key needed)
- OpenAI
- OpenRouter
- Subquadratic
- Z.ai

## Tech Stack

| Component   | Role                                      |
|-------------|-------------------------------------------|
| FastAPI     | HTTP API                                  |
| LangChain   | Provider integrations and agent runtime   |
| Langfuse    | Tracing and observability                 |
| PostgreSQL  | Application data and conversation threads |
| Redis       | Session storage and caching               |
| Qdrant      | Vector store for files, skills, memories  |
| Firecrawl   | Web search                                |
| Frankfurter | Daily exchange rates for cost conversion  |
| GCP OAuth2  | Google login                              |
| Docker      | Container image                           |
| Kubernetes  | Deployment (with Keel for auto-updates)   |

## Getting Started
SynapseAPI needs some configuration before it can answer its first request: a PostgreSQL database, Redis, encryption keys, a client, a provider, and a spend limit. [SETUP.md](SETUP.md) walks through all of it, for local development and for Kubernetes.

## Usage Example
`POST /api/v1/responses` follows the [Open Responses](https://www.openresponses.org/specification) standard (version 2026-04-24). Send a prompt to a model:

```bash
curl -X POST http://localhost:8000/api/v1/responses \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <your-api-key>" \
  -d '{
        "model": "Anthropic/<model-name>",
        "input": "Explain what a synapse is in one sentence."
      }'
```

Every request needs your API key, in the `X-API-Key` header or, on this endpoint, as a Bearer token. Clients of type `web_app` also send the session cookie they receive after a Google login.

To continue the conversation, send the `id` of the response as `previous_response_id` with your next request. To talk to a stored agent, use `"model": "agent/<agent-id>"`. Add `"stream": true` to stream the response.

### Transcribing audio
`POST /api/v1/inference/transcription` takes an audio file as `multipart/form-data` in the `file` field:

```bash
curl -X POST http://localhost:8000/api/v1/inference/transcription \
  -H "X-API-Key: <your-api-key>" \
  -F "file=@recording.mp3"
```

It returns the transcription's `transcription_id`, its `text` and its `transcription_cost_usd`.

- **Access:** the user needs transcription access, which an admin gives with `PATCH /admin/users/{user_id}/privileges`. `GET /user/me` shows it as `has_transcription_access`.
- **Files:** at most 5 MB, ending in `.flac`, `.m4a`, `.mp3`, `.mp4`, `.mpeg`, `.mpga`, `.ogg`, `.wav` or `.webm`. Files that are too large, empty or in another format are refused before OpenAI is called.
- **Setup:** the OpenAI provider needs an unexpired API key. The API key can also be sent as a Bearer token on this endpoint.

### Using existing tools
Clients made for Open Responses or for OpenAI's Responses API can use SynapseAPI. Set their base URL to `http://localhost:8000/api/v1` and use your API key as theirs.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/api/v1", api_key="<your-api-key>")
response = client.responses.create(
    model="Anthropic/<model-name>",  # or "agent/<agent-id>" for a stored agent
    input="Explain what a synapse is in one sentence.",
)
print(response.output_text)
```

- **Continuing:** send `previous_response_id`, or the full history as `input`. A response created with `store: false` can't be continued by ID. `store` doesn't affect Langfuse tracing.
- **Tools:** `function` tools are run by the client. SynapseAPI runs the tools of a stored agent, and those you add to `tools` when using a model directly: `synapse:web_search`, `synapse:file_search`, `synapse:memory_search`, `synapse:skill_search` and `synapse:mcp` (with the `id` of an MCP server you have access to), e.g. `{"type": "synapse:web_search"}`. Their calls are returned as `synapse:tool_call` items.
- **Extra setting:** `top_k`, which isn't part of the standard.
- **OpenAI only:** `reasoning`, `text.verbosity`, `presence_penalty` and `frequency_penalty`. Other models reject the penalties and ignore the rest.
- **Not supported:** the WebSocket transport, `/responses/compact`, item references, `background`, `max_tool_calls`, log probabilities and encrypted reasoning (`reasoning.encrypted_content` in `include` is ignored). Image and file URLs don't work with Google and Ollama models; send base64 data instead.

### Using with opencode
[opencode](https://opencode.ai) can use SynapseAPI as a custom provider. Add it to `~/.config/opencode/opencode.json`, or to an `opencode.json` in your project:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "synapse": {
      "npm": "@ai-sdk/openai",
      "name": "SynapseAPI",
      "options": {
        "baseURL": "http://localhost:8000/api/v1",
        "apiKey": "{env:SYNAPSE_API_KEY}"
      },
      "models": {
        "Anthropic/<model-name>": {
          "name": "Claude via SynapseAPI",
          "limit": { "context": 200000, "output": 32000 }
        },
        "agent/<agent-id>": { "name": "My SynapseAPI agent" }
      }
    }
  }
}
```

- `@ai-sdk/openai` makes opencode use `/responses`. `@ai-sdk/openai-compatible` uses Chat Completions, which SynapseAPI doesn't offer.
- The model keys are SynapseAPI's model names, `<provider>/<model>` as listed by `GET /providers/models`, or `agent/<agent-id>` for a stored agent.
- A `user_cli` client suits opencode. Set its API key in `SYNAPSE_API_KEY`, or add it with opencode's `/connect` command (choose **Other** and use the provider ID `synapse`) and leave out `apiKey`.
- opencode sends the full conversation with every request and `store: false`, so its responses aren't stored by SynapseAPI. Their token usage and cost are still recorded.

## API Overview
All endpoints are prefixed with `/api/v1`. Full interactive documentation is available at `/docs` (Swagger UI) or `/redoc` (ReDoc) while the server is running.

| Area         | Endpoints                                                                 | Purpose                                         |
|--------------|---------------------------------------------------------------------------|-------------------------------------------------|
| Inference    | `POST /responses`                                                         | Chat with a model or a stored conversational agent, following the [Open Responses](https://www.openresponses.org) standard |
| Inference    | `POST /inference/decision`                                                | Get a decision from a stored decision agent     |
| Inference    | `POST, GET /inference/translation`                                        | Translate text and list supported languages     |
| Inference    | `POST /inference/transcription`                                           | Transcribe an uploaded audio file (requires transcription access) |
| Agents       | `GET /agents?agent_type=Conversational\|Decision`                         | List your agents of a type (default `Conversational`) |
| Playground   | `POST, GET, PUT, DELETE /playground/conversational-agent`                 | Create and manage a single conversational agent |
| Playground   | `POST, GET, PUT, DELETE /playground/decision-agent`                       | Create and manage a single decision agent       |
| Share        | `GET, POST, DELETE /share/agent`                                          | List, grant, and revoke users' access to your agents |
| Auth         | `GET /auth/google/login`, `GET /auth/google/callback`, `POST /auth/logout` | Google login, and logout for `web_app` clients (needs the API key and the session cookie; ends the session and removes the cookie) |
| User         | `GET /user/me`                                                            | Current user                                    |
| User         | `GET /user/me/spend?period=current_month\|last_month`                     | Your spend, token usage, transcription duration and spend limit for a month (default `current_month`) |
| Documents    | `GET, DELETE /documents`                                                  | List and remove uploaded documents              |
| Skills       | `POST, GET, PUT /documents/skill`                                         | Manage skills                                   |
| Vectors      | `POST /documents/vector-store/add`, `POST /documents/vector-store/search` | Store and search documents                      |
| Providers    | `GET /providers/models`, `GET /providers/models/sampling`, `GET /providers/configuration` | Available models and provider setup |
| Tools        | `GET /tools/mcp`                                                          | Active MCP servers you have access to (Admins: all) |
| Health       | `GET /root`, `GET /status`                                                | Service info and health check                   |
| Admin        | `GET, POST /admin/models`, `PATCH, DELETE /admin/models/{id}`             | List, allow, enable/disable or remove (if never used) models per Provider (Admin only) |
| Admin        | `GET, POST, DELETE /admin/providers`, `PATCH /admin/providers/{provider_id}` | List, register, update (base URL, Responses API, enable/disable) or remove (if without models) providers (Admin only) |
| Admin        | `GET, POST /admin/provider-keys`, `PUT /admin/provider-keys/rotate/{provider_id}`, `POST /admin/provider-keys/deactivate` | View provider API key status, add a key to a provider, replace its key with a new one, or deactivate its key (Admin only) |
| Admin        | `GET, POST, DELETE /admin/tools/mcp`, `PATCH /admin/tools/mcp/{mcp_id}`   | List (including disabled), register, update or remove MCP servers (Admin only) |
| Admin        | `GET /admin/tools/mcp-access/{mcp_id}`, `POST, DELETE /admin/tools/mcp-access` | List, grant or revoke users' access to an MCP server (Admin only) |
| Admin        | `GET /admin/users?email=`                                                 | Look up users and their client by email (Admin only) |
| Admin        | `GET, PATCH /admin/users/{user_id}/privileges`                            | View or change a user's transcription access and spend limit in USD. A privilege without a record is created on the first change (Admin only) |
| Admin        | `GET /admin/user-spend/user/{user_id}/summary?period=current_month\|last_month`, `GET /admin/user-spend/aggregate/summary?period=current_month\|last_month` | Spend, token usage and transcription duration per model for one user (with their limit) or across all users, for a month (default `current_month`) (Admin only) |

## Contributing
PRs are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, linting, and code conventions. For security issues, please see [SECURITY.md](SECURITY.md).

## License
MIT. See [LICENSE](LICENSE).
