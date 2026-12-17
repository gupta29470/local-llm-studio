from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from studio.inference.streaming import stream_tokens
from studio.serving.api import GenerateRequest, create_app

DONE = "data: [DONE]" + chr(10) + chr(10)

def sse_frame(payload: dict) -> str:
    # Encode one event as a Server-Sent Events frame.
    body = json.dumps(payload, ensure_ascii=False)
    return "data: " + body + chr(10) + chr(10)

def stream_frames(runtime, request: GenerateRequest) -> Iterator[str]:
    # Yield SSE frames, one per text chunk, then a terminator.
    yield sse_frame({"event": "start", "max_tokens": request.max_tokens})

    index = 0
    try:
        for chunk in stream_tokens(
            runtime.engine,
            request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        ):
            yield sse_frame({"token": chunk, "index": index})
            index += 1
    except Exception as exc:
        yield sse_frame({"error": str(exc)})
        return
    
    yield sse_frame({"event": "done", "frames": index})
    yield DONE

def create_stream_app(runtime) -> FastAPI:
    # The lesson 27 app plus a streaming generation endpoint.
    app = create_app(runtime)

    @app.post("/generate/stream")
    def generate_stream(request: GenerateRequest) -> StreamingResponse:
        if not runtime.is_loaded:
            raise HTTPException(status_code=503, detail="model not loaded")
        return StreamingResponse(
            stream_frames(runtime, request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app