from decimal import Decimal
from typing import Annotated, Any
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


# Client tool models
class ClientToolCreate(BaseModel):
    """A tool that the client runs itself, such as a shell command on the user's machine.

    The model can call it like any other tool. Instead of running it, the API returns
    the call to the client, which sends the result back with its next request.
    """

    name: Annotated[
        str,
        Field(
            pattern=r"^[a-zA-Z0-9_-]{1,64}$",
            description="Name of the tool, unique among all tools of the request.",
        ),
    ]
    description: Annotated[
        str, Field(min_length=1, description="Tells the model what the tool does.")
    ]
    input_schema: Annotated[
        dict[str, Any],
        Field(description="JSON Schema of the tool's arguments. Must be an object."),
    ]

    @model_validator(mode="after")
    def validate_object_schema(self):
        if self.input_schema.get("type") != "object":
            raise ValueError("input_schema must be a JSON Schema with type 'object'.")
        return self


# Decision models
class DecisionCreate(BaseModel):
    """Request body for a decision by a stored Decision Agent."""

    agent_id: Annotated[UUID, Field(description="ID of the stored Decision Agent.")]
    state: Annotated[
        str | dict[str, str],
        Field(
            description=(
                "The situation to decide on. A string if the Agent's state type is "
                "'text', or an object of field name to value if it is 'fields'."
            )
        ),
    ]


class DecisionRead(BaseModel):
    """A decision as returned by the API."""

    agent_id: Annotated[UUID, Field(description="ID of the Decision Agent.")]
    answers: Annotated[
        dict[str, dict[str, Any]],
        Field(
            description="Answers keyed by question name, as returned by the provider."
        ),
    ]


# Translation models
class TranslationModel(BaseModel):
    """The model used to translate the prompt."""

    provider: Annotated[
        str, Field(min_length=1, description="Model provider, e.g. 'Ollama-1'.")
    ]
    name: Annotated[
        str,
        Field(
            min_length=1,
            description="Provider-specific translation model name, e.g. 'translategemma:latest'.",
        ),
    ]


class TranslationParameters(BaseModel):
    temperature: Annotated[
        float, Field(ge=0.0, le=2.0, description="Controls randomness of the output.")
    ] = 0.1


class TranslationCreate(BaseModel):
    model: Annotated[
        TranslationModel, Field(description="The translation model to use.")
    ]
    from_lang_code: Annotated[str, Field(description="Language code of the prompt.")]
    to_lang_code: Annotated[str, Field(description="Language code to translate to.")]
    parameters: Annotated[
        TranslationParameters, Field(description="Sampling parameters for the model.")
    ] = Field(default_factory=TranslationParameters)
    prompt: Annotated[str, Field(min_length=1, description="The text to translate.")]


class TranslationRead(BaseModel):
    model: TranslationModel
    prompt: str
    translation: str
    from_lang_code: str
    to_lang_code: str


class TranslationLanguagesRead(BaseModel):
    languages: list[str]


# Vector embedding models
class VectorEmbeddingModel(BaseModel):
    """The embedding model used to generate the vector embedding."""

    provider: Annotated[
        str, Field(min_length=1, description="Model provider, e.g. 'openai'.")
    ]
    name: Annotated[
        str, Field(min_length=1, description="Provider-specific embedding model name.")
    ]


class VectorEmbeddingCreate(BaseModel):
    model: Annotated[
        VectorEmbeddingModel, Field(description="The embedding model to use.")
    ]
    prompt: Annotated[str, Field(min_length=1, description="The text to embed.")]
    dimensions: Annotated[
        int | None,
        Field(
            gt=0,
            description="Requested embedding size. Uses the model's default if omitted; not all providers support it.",
        ),
    ] = None


class VectorEmbeddingRead(BaseModel):
    model: VectorEmbeddingModel
    prompt: str
    dimensions: int
    embedding: list[float]


class TranscriptionRead(BaseModel):
    """A transcription as returned by the API."""

    transcription_id: Annotated[UUID, Field(description="ID of the transcription.")]
    transcribed_text: Annotated[str, Field(description="The transcribed text.")]
    transcription_cost_usd: Annotated[
        Decimal, Field(description="Cost of the transcription in USD.")
    ]
