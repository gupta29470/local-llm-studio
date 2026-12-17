from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from studio.inference.settings import GenerationSettings

MAX_STOP_SEQUENCES = 4
MAX_STOP_LENGTH = 32

class GenerationRequest(BaseModel):
    # The HTTP contract for one generation request.

    prompt: str = Field(min_length=1, max_length=8192)
    max_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int | None = Field(default=None, ge=1, le=1000)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=2.0)
    seed: int | None = Field(default=None, ge=0)
    stop: list[str] = Field(default_factory=list, max_length=MAX_STOP_SEQUENCES)

    @field_validator("prompt")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank")
        return value

    @field_validator("stop")
    @classmethod
    def _check_stop(cls, value: list[str]) -> list[str]:
        for sequence in value:
            if not sequence:
                raise ValueError("stop sequences must not be empty")
            if len(sequence) > MAX_STOP_LENGTH:
                raise ValueError(
                    f"stop sequences must be at most {MAX_STOP_LENGTH} chars"
                )
        return value

def to_settings(request: GenerationRequest) -> GenerationSettings:
    # Translate the HTTP contract into the domain object.
    try:
        return GenerationSettings(
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            seed=request.seed,
            stop=tuple(request.stop),
        )
    except ValueError as exc:
        raise ValueError(f"invalid generation settings: {exc}") from exc

def check_budget(
    prompt_tokens: int,
    max_tokens: int,
    context_window: int,
) -> None:
    # Refuse a request the context window cannot hold.
    if prompt_tokens < 0:
        raise ValueError("prompt_tokens must be >= 0")
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    if context_window < 1:
        raise ValueError("context_window must be >= 1")

    total = prompt_tokens + max_tokens
    if total > context_window:
        raise ValueError(
            f"request needs {total} tokens "
            f"({prompt_tokens} prompt + {max_tokens} output) "
            f"but the context window is {context_window}"
        )