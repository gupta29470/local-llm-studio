from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from studio.serving.runtime import ModelRuntime

class GenerateRequest(BaseModel):
    # What a caller may ask for.

    prompt: str = Field(min_length=1, max_length=8192)
    max_tokens: int = Field(default=16, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

class GenerateResponse(BaseModel):
    # What a caller gets back.

    text: str
    prompt_tokens: int
    new_tokens: int
    total_seconds: float
    tokens_per_second: float

class HealthResponse(BaseModel):
    status: str
    loaded: bool
    warm: bool
    model: str

def create_app(runtime: ModelRuntime) -> FastAPI:
    # Build the API around an already-constructed runtime.
    app = FastAPI(
        title="Local LLM Studio",
        version="0.1.0",
        description="Local inference over a resident model.",
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok" if runtime.is_loaded else "cold",
            loaded=runtime.is_loaded,
            warm=runtime.is_warm,
            model=runtime.model_path.name,
        )

    @app.get("/stats")
    def stats() -> dict:
        return runtime.report()

    @app.post("/generate", response_model=GenerateResponse)
    def generate(request: GenerateRequest) -> GenerateResponse:
        try:
            result = runtime.generate(
                prompt=request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"generation failed: {exc}"
            ) from exc

        return GenerateResponse(
            text=result["text"],
            prompt_tokens=int(result["prompt_tokens"]),
            new_tokens=int(result["new_tokens"]),
            total_seconds=float(result["total"]),
            tokens_per_second=float(result["tokens_per_second"]),
        )

    return app