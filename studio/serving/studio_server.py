"""
Local LLM Studio — the product HTTP server.

One FastAPI app over a `Studio` (lesson 48), exposing everything the interface
needs and serving the interface itself:

    GET  /                  the app (static files)
    GET  /health            liveness and readiness
    GET  /stats             counters and memory
    GET  /models            what is installed
    GET  /system            model facts and capacity
    GET  /reports           benchmarks and experiments on disk
    GET  /reports/{kind}/{name}   one full report
    POST /generate          one completion
    POST /generate/stream   SSE token stream

Why a new module instead of extending `studio/serving/api.py`: that file is the
lesson 27-30 teaching artifact, built around `ModelRuntime` and its uncached
engine. The product needs the cached engine (26 ms/token against 286) and the
Studio facade. Keeping them separate keeps the lessons honest and the product fast.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from studio.serving.logbus import debug, error, info, summary as log_summary, tail as log_tail, warn
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
REPORT_DIR = Path(__file__).resolve().parents[2] / "reports"


def _physical_memory_bytes() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        pass
    try:
        import subprocess

        value = subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"], text=True, timeout=2
        ).strip()
        if value.isdigit():
            return int(value)
    except Exception:
        pass
    return 36_000_000_000


# Keep the same safety margin as the old 36 GB budget, but derive it from the
# machine instead of hard-coding one host.
TOTAL_MEMORY = int(_physical_memory_bytes() * 0.93)
CACHE_BYTES_PER_TOKEN = 114_688   # lesson 39's measured value
OUTPUT_TOKEN_LIMIT = 10_240
MAX_CONCURRENT_REQUESTS = max(
    1, int(os.environ.get("STUDIO_MAX_CONCURRENCY", "5"))
)
MAX_REQUEST_TOKENS = max(
    1024, int(os.environ.get("STUDIO_MAX_REQUEST_TOKENS", str(131072 // 5)))
)
REQUEST_QUEUE_LIMIT = max(
    0, int(os.environ.get("STUDIO_REQUEST_QUEUE_LIMIT", "10"))
)
REQUEST_QUEUE_TIMEOUT = max(
    1.0, float(os.environ.get("STUDIO_REQUEST_QUEUE_TIMEOUT", "30"))
)
DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "ecom_sft.jsonl"


def _agent_products(result: dict) -> list[dict]:
    """Extract product records returned by agent tool calls.

    ``search_products`` returns an object with a nested ``products`` array,
    while ``get_product`` returns one record at the top level. Both must reach
    the UI so it can render product cards and the product-detail dialog.
    """
    from studio.store.tools import get_product

    products: dict[str, dict] = {}
    for group in result.get("tool_groups", []):
        for response in group.get("responses", []):
            name = response.get("name")
            if name not in ("get_product", "search_products"):
                continue
            data = response.get("response")
            if name == "search_products" and isinstance(data, dict):
                rows = data.get("products") or []
            elif isinstance(data, list):
                rows = data
            elif isinstance(data, dict):
                rows = [data]
            else:
                rows = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                sku = row.get("sku")
                if not sku:
                    continue
                if sku in products:
                    products[sku].update({
                        key: value for key, value in row.items()
                        if value not in (None, [], {})
                    })
                else:
                    products[sku] = dict(row)
    return [
        get_product(sku) or product
        for sku, product in products.items()
    ]


class _RequestGate:
    """Process-wide admission control for the shared model.

    A request holds a slot for its whole generation (or streamed response).
    Waiting requests are bounded; beyond that the server answers 429 instead of
    piling up work and exhausting unified memory.
    """

    def __init__(self, limit: int, queue_limit: int, timeout: float):
        self.limit = limit
        self.queue_limit = queue_limit
        self.timeout = timeout
        self._condition = threading.Condition()
        self.active = 0
        self.waiting = 0
        self.rejected = 0

    def acquire(self) -> bool:
        deadline = time.monotonic() + self.timeout
        with self._condition:
            if self.active < self.limit:
                self.active += 1
                return True
            if self.waiting >= self.queue_limit:
                self.rejected += 1
                return False
            self.waiting += 1
            try:
                while self.active >= self.limit:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.rejected += 1
                        return False
                    self._condition.wait(remaining)
                self.active += 1
                return True
            finally:
                self.waiting -= 1

    def release(self) -> None:
        with self._condition:
            if self.active > 0:
                self.active -= 1
            self._condition.notify()

    def acquire_or_429(self) -> None:
        if not self.acquire():
            raise HTTPException(
                status_code=429,
                detail=(
                    f"the model is busy ({self.limit} concurrent requests, "
                    f"{self.queue_limit} queued); retry shortly"
                ),
            )

    def snapshot(self) -> dict:
        with self._condition:
            return {
                "limit": self.limit,
                "active": self.active,
                "waiting": self.waiting,
                "rejected": self.rejected,
                "queue_limit": self.queue_limit,
                "timeout_seconds": self.timeout,
            }


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20000)
    max_tokens: int = Field(default=4096, ge=1, le=10240)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=1000)
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=2.0)
    seed: int | None = Field(default=None, ge=0)
    system_prompt: str = ""
    variant: str = "base"
    grounded: bool = False
    grounded_llm: bool = True
    messages: list[dict[str, Any]] = Field(default_factory=list)
    tool_mode: bool = True


def _stop_ids(engine) -> set:
    # This checkpoint ends a turn with `<turn|>` (id 106), which is NOT
    # eos_token_id (1). Checking only eos made every chat run to max_tokens,
    # which is why a 10240-token setting looked like a frozen reply.
    ids = {engine.tokenizer.eos_token_id}
    for marker in ("<turn|>", "<end_of_turn>"):
        try:
            encoded = engine.tokenizer.encode(marker, add_special_tokens=False)
        except Exception:
            continue
        if len(encoded) == 1:
            ids.add(encoded[0])
    return {i for i in ids if i is not None}


def _degenerate(ids: list, min_run: int = 8, max_period: int = 4,
                min_cycles: int = 5) -> str | None:
    # Detect a collapsed generation: either the same token over and over, or a
    # short cycle repeating. The fine-tuned adapter does this (`????…`) while the
    # base model does not, and without a guard it can burn thousands of tokens.
    if len(ids) < min_run:
        return None

    run = 1
    for i in range(len(ids) - 2, -1, -1):
        if ids[i] == ids[-1]:
            run += 1
        else:
            break
    if run >= min_run:
        return f"repeat:{run}"

    for period in range(2, max_period + 1):
        need = period * min_cycles
        if len(ids) < need:
            continue
        window = ids[-need:]
        if all(window[i] == window[i % period] for i in range(need)):
            return f"cycle:{period}x{min_cycles}"
    return None


def _sse(payload: dict) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + chr(10) + chr(10)

def _planner_completion(engine, system: str, user: str) -> str:
    from studio.inference.settings import GenerationSettings, sample_token

    import mlx.core as mx

    text = engine.chat_prompt((system.rstrip() + "\n\n" + user).strip())
    ids = engine.encode(text)
    settings = GenerationSettings(max_tokens=160, temperature=0.0)
    cache = engine.new_cache()
    logits = engine.forward(ids, cache)
    mx.eval(logits)
    key = mx.random.key(0)
    generated: list[int] = []
    stop = _stop_ids(engine)
    for _ in range(settings.max_tokens):
        key, subkey = mx.random.split(key)
        token = sample_token(
            logits[0, -1], settings, recent_ids=tuple(generated), key=subkey
        )
        if token in stop:
            break
        generated.append(token)
        logits = engine.forward([token], cache)
        mx.eval(logits)
    return engine.decode(generated)


def _prompt_for_generate(
    request: GenerateRequest,
    engine=None,
    *,
    allow_base_tools: bool = False,
) -> tuple[str, dict]:
    from studio.store.persona import AGENT_NAME, GENERAL_PERSONA
    from studio.store.planner import plan_with_llm
    from studio.store.router import prepare_for_chat

    # The variant owns the mode: Base is general chat by default, even if an
    # old client still sends the removed Store-mode flag. --base-tools is the
    # evaluation switch that lets Base take the same grounded path as
    # Finetuned so the adapter has a tool-enabled control.
    grounded = bool(
        request.grounded
        and (request.variant != "base" or allow_base_tools)
    )
    system = request.system_prompt
    if not grounded and not system.strip():
        system = GENERAL_PERSONA

    llm_plan = None
    if grounded and request.grounded_llm and engine is not None:
        def llm_plan(message: str):
            return plan_with_llm(
                message,
                lambda sys, user: _planner_completion(engine, sys, user),
            )

    text, meta = prepare_for_chat(
        request.prompt,
        system,
        grounded=grounded,
        llm_plan=llm_plan,
    )
    if grounded or not request.system_prompt.strip():
        meta["agent"] = AGENT_NAME
    return text, meta


# ---------------------------------------------------------------------------
# app
# ---------------------------------------------------------------------------
def build_app(studio, adapter_path=None, *, base_tools=False) -> FastAPI:
    app = FastAPI(title="Local LLM Studio", version="1.0.0")
    gate = _RequestGate(
        MAX_CONCURRENT_REQUESTS, REQUEST_QUEUE_LIMIT, REQUEST_QUEUE_TIMEOUT
    )
    app.state.request_gate = gate
    # MLX on one Metal device is not safe for concurrent forward passes. The
    # admission gate lets up to five requests into the queue; this lock keeps
    # the shared engine single-writer while they wait their turn.
    model_lock = threading.Lock()
    app.state.model_lock = model_lock

    # Two variants: the raw checkpoint and the same checkpoint plus the LoRA
    # adapter. The second loads lazily on first use, so a session that never
    # touches it never pays the extra 4.2 GB.
    _variants = {"base": studio, "finetuned": None}

    def variant_for(name: str):
        if name not in ("base", "finetuned"):
            raise HTTPException(status_code=422,
                                detail="variant must be 'base' or 'finetuned'")
        if name == "base":
            return studio
        if not adapter_path:
            raise HTTPException(status_code=404,
                                detail="no adapter configured (start with --adapter)")
        if _variants["finetuned"] is None:
            tuned = type(studio)(studio.models_root, adapter_path)
            tuned.select(studio.selected)
            tuned.load()
            _variants["finetuned"] = tuned
        return _variants["finetuned"]

    # Lets the CLI warm the second variant at startup instead of on first
    # request. Both engines then live in memory together (~8.4 GB).
    app.state.variant_for = variant_for

    def _use_tool_agent(request: GenerateRequest) -> bool:
        # Finetuned is the store chat; Base is the general-chat variant.
        # --base-tools is evaluation-only: it runs Base through the same
        # store-agent path so the adapter has a fair, tool-enabled control.
        return bool(
            request.tool_mode
            and request.grounded
            and (
                (request.variant == "finetuned" and adapter_path)
                or (request.variant == "base" and base_tools)
            )
        )

    def _agent_messages(request: GenerateRequest) -> list[dict]:
        messages = [
            dict(item)
            for item in request.messages
            if isinstance(item, dict)
        ]
        if not messages:
            return [{"role": "user", "content": request.prompt}]
        if messages[-1].get("role") == "user":
            messages[-1]["content"] = request.prompt
        else:
            messages.append({"role": "user", "content": request.prompt})
        return messages

    def _agent_tool_names(result: dict) -> list[str]:
        names: list[str] = []
        for group in result.get("tool_groups", []):
            for call in group.get("calls", []):
                name = call.get("name")
                if name and name not in names:
                    names.append(name)
        return names

    def _record_agent_cache(target, result: dict) -> None:
        """Feed tool-agent prefix reuse into the session cache counters."""
        pool = getattr(target, "_pool", None)
        if pool is None:
            return
        pool.record_reuse(
            hits=int(result.get("cache_hits") or 0),
            misses=int(result.get("cache_misses") or 0),
            tokens_saved=int(result.get("cached_tokens") or 0),
        )

    # --- logging ----------------------------------------------------------
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        import time as _time

        started = _time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            error("http.crash", path=request.url.path, error=str(exc)[:120])
            raise
        elapsed = (_time.perf_counter() - started) * 1e3
        if response.status_code >= 500:
            writer = error
        elif response.status_code >= 400:
            writer = warn
        else:
            writer = debug
        poll = request.url.path in ("/health", "/stats")
        writer(
            "http.poll" if poll else "http",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            ms=round(elapsed, 1),
        )
        response.headers["X-Studio-Ms"] = f"{elapsed:.1f}"
        return response

    info("app.ready", models_root=str(studio.models_root),
         model=studio.selected, adapter=Path(adapter_path).name if adapter_path else None)

    @app.get("/logs")
    def logs(limit: int = 200, level: str | None = None) -> dict:
        return {"entries": log_tail(limit, level), "summary": log_summary()}

    # --- ui ---------------------------------------------------------------
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    def index():
        page = WEB_DIR / "index.html"
        if not page.exists():
            raise HTTPException(status_code=500, detail="interface not built")
        return FileResponse(page)

    # --- telemetry --------------------------------------------------------
    @app.get("/health")
    def health() -> dict:
        adapter_name = Path(adapter_path).name if adapter_path else None
        return {
            "status": "ok" if studio.loaded else "cold",
            "loaded": studio.loaded,
            "model": studio.selected,
            "adapter": adapter_name,
            "variants": {
                "base": studio.loaded,
                "finetuned": _variants["finetuned"] is not None
                and _variants["finetuned"].loaded,
                "adapter_configured": adapter_path is not None,
                "base_tools": bool(base_tools),
            },
            "budget": {
                **gate.snapshot(),
                "max_tokens_per_request": MAX_REQUEST_TOKENS,
            },
        }

    @app.get("/stats")
    def stats(variant: str = "base") -> dict:
        # Counters are summed across every loaded variant: a request served by
        # the finetuned engine is still a request this process handled, and
        # reporting 0 because the base engine was idle is just wrong.
        payload = studio.stats()
        others = [v for v in _variants.values() if v is not None and v is not studio]
        payload["requests"] = studio.requests + sum(v.requests for v in others)
        payload["new_tokens"] = studio.new_tokens + sum(v.new_tokens for v in others)
        cache = payload.get("prefix_cache")
        if cache is not None and others:
            for other in others:
                other_cache = other.stats().get("prefix_cache")
                if other_cache:
                    for key in ("hits", "misses", "tokens_saved"):
                        cache[key] = cache.get(key, 0) + other_cache.get(key, 0)
        if cache is not None:
            total_lookups = cache.get("hits", 0) + cache.get("misses", 0)
            cache["requests"] = total_lookups
            cache["hit_rate"] = (
                cache.get("hits", 0) / total_lookups if total_lookups else 0.0
            )
        return payload

    @app.get("/models")
    def models() -> dict:
        info("models.list")
        rows = []
        for entry in studio.models():
            path = Path(entry["path"])
            size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
            rows.append({
                "name": entry["name"],
                "complete": entry["complete"],
                "path": str(path),
                "size_gb": round(size / 1e9, 2),
                "active": entry["name"] == studio.selected,
            })
        return {"models": rows, "selected": studio.selected}

    @app.get("/system")
    def system() -> dict:
        debug("system.inspect")
        from studio.models.loader import read_spec

        payload: dict = {
            "loaded": studio.loaded,
            "adapter": studio.adapter_path.name if studio.adapter_path else None,
            "variants": {
                "base": studio.loaded,
                "finetuned": _variants["finetuned"] is not None
                and _variants["finetuned"].loaded,
                "adapter_configured": adapter_path is not None,
                "base_tools": bool(base_tools),
            },
        }
        if not studio.loaded:
            return payload

        spec = read_spec(Path(studio._model_path))
        total_params = spec.total_params
        packed_bytes = spec.total_params * (spec.quantization_bits or 16) / 8

        memory = studio.stats().get("memory", {})
        # Budget against what is actually RESIDENT, not the packed tensor size:
        # the model occupies 4.20 GB once loaded (lesson 12/39), not 2.26.
        resident_bytes = memory.get("active_gb", 0) * 1e9 or packed_bytes
        available = max(0.0, TOTAL_MEMORY - resident_bytes)

        capacity = []
        for context in (1024, 4096, 8192, 32768, 131072):
            per_request = context * CACHE_BYTES_PER_TOKEN
            capacity.append({
                "context": context,
                "cache_gb": round(per_request / 1e9, 2),
                "requests": int(available // per_request),
            })
        payload.update({
            "spec": {
                "path": spec.path,
                "architecture": spec.architecture,
                "model_type": spec.model_type,
                "layers": spec.n_layers,
                "hidden": spec.hidden_size,
                "heads": spec.n_heads,
                "kv_heads": spec.n_kv_heads,
                "head_dim": spec.head_dim,
                "vocab": spec.vocab_size,
                "intermediate": spec.intermediate_size,
                "context_length": spec.context_length,
                "quantization_bits": spec.quantization_bits,
                "total_params": total_params,
                "weight_bytes": resident_bytes,
                "packed_bytes": packed_bytes,
            },
            "capacity": capacity,
            "memory": memory,
            "load_seconds": round(studio.load_seconds, 2),
        })
        return payload

    @app.get("/adapter/prompts")
    def adapter_prompts() -> dict:
        # The questions the adapter was trained on, so the interface can show
        # what it should answer differently from the base model.
        info("adapter.prompts", adapter=Path(adapter_path).name if adapter_path else None)
        rows = []
        if DATA_FILE.exists():
            for line in DATA_FILE.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                rows.append({
                    "prompt": item.get("prompt", ""),
                    "response": item.get("response", ""),
                    "split": item.get("split", "train"),
                })
        return {
            "adapter": Path(adapter_path).name if adapter_path else None,
            "configured": adapter_path is not None,
            "examples": rows,
        }

    # --- reports ----------------------------------------------------------
    @app.get("/reports")
    def reports() -> dict:
        from studio.dashboard import discover

        found = discover(REPORT_DIR)
        info("reports.list", benchmarks=sum(1 for r in found["rows"] if r["kind"] == "benchmark"),
             experiments=sum(1 for r in found["rows"] if r["kind"] == "experiment"),
             problems=len(found["problems"]))
        benchmarks = [r for r in found["rows"] if r["kind"] == "benchmark"]
        experiments = [r for r in found["rows"] if r["kind"] == "experiment"]
        return {
            "benchmarks": benchmarks,
            "experiments": experiments,
            "problems": found["problems"],
        }

    @app.get("/reports/{kind}/{name}")
    def report_detail(kind: str, name: str) -> dict:
        if kind not in ("benchmark", "experiment"):
            raise HTTPException(status_code=422, detail="kind must be benchmark or experiment")
        info("reports.detail", kind=kind, name=name)
        path = REPORT_DIR / name
        if path.suffix != ".json":
            path = path.with_suffix(".json")
        if not path.exists() or path.parent != REPORT_DIR:
            raise HTTPException(status_code=404, detail="report not found")
        try:
            return json.loads(path.read_text())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # --- generation -------------------------------------------------------
    def _check_budget(engine, ids, max_tokens: int) -> None:
        # Refuse a request the context window cannot hold, BEFORE generating.
        # Lesson 29's arithmetic: tokens x cache is the memory cost, and the
        # model simply cannot attend past its window.
        limit = 131072
        if len(ids) + max_tokens > MAX_REQUEST_TOKENS:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"request needs {len(ids) + max_tokens} tokens "
                    f"({len(ids)} prompt + {max_tokens} output); the per-request "
                    f"budget is {MAX_REQUEST_TOKENS} tokens"
                ),
            )
        from studio.models.loader import read_spec

        try:
            limit = read_spec(Path(studio._model_path)).context_length
        except Exception:
            pass
        if len(ids) + max_tokens > limit:
            raise HTTPException(
                status_code=422,
                detail=f"request needs {len(ids) + max_tokens} tokens "
                       f"({len(ids)} prompt + {max_tokens} output) but the "
                       f"context window is {limit}",
            )

    def _settings(request: GenerateRequest):
        from studio.inference.settings import GenerationSettings

        return GenerationSettings(
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            repetition_penalty=request.repetition_penalty,
            seed=request.seed,
        )

    @app.get("/product/{sku}")
    def product_detail(sku: str) -> dict:
        from studio.store.tools import get_product

        try:
            product = get_product(sku)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if product is None:
            raise HTTPException(status_code=404, detail="product not found")
        return product

    @app.post("/generate")
    def generate(request: GenerateRequest) -> dict:
        gate.acquire_or_429()
        try:
            with model_lock:
                return _generate_impl(request)
        finally:
            gate.release()

    def _generate_impl(request: GenerateRequest) -> dict:
        from studio.inference.settings import sample_token

        settings = _settings(request)
        target = variant_for(request.variant)
        engine = target.engine

        if _use_tool_agent(request):
            from studio.inference.agent import run_tool_turn

            try:
                result = run_tool_turn(
                    engine,
                    _agent_messages(request),
                    max_new_tokens=min(max(1, request.max_tokens), 1024),
                    prompt_token_limit=(
                        MAX_REQUEST_TOKENS - min(max(1, request.max_tokens), 1024)
                    ),
                    max_tool_groups=4,
                )
            except Exception as exc:
                warn(
                    "tool.agent_failed",
                    variant=request.variant,
                    error=f"{type(exc).__name__}: {exc}"[:200],
                )
            else:
                target.requests += 1
                target.new_tokens += int(result["generated_tokens"])
                _record_agent_cache(target, result)
                names = _agent_tool_names(result)
                info(
                    "tool.agent_done",
                    variant=request.variant,
                    tools=names,
                    tokens=result["generated_tokens"],
                    prompt_tokens=result["prompt_tokens"],
                    prefilled_tokens=result["prefilled_tokens"],
                    cached_tokens=result["cached_tokens"],
                    cache_hits=result.get("cache_hits", 0),
                    cache_misses=result.get("cache_misses", 0),
                    history_dropped=result["history_dropped"],
                    pinned_facts=result.get("pinned_facts"),
                    router_fallback=result.get("router_fallback"),
                    details_added=result.get("details_added"),
                    elapsed_ms=round(result["total_seconds"] * 1000, 1),
                )
                return {
                    "variant": request.variant,
                    "stopped": result["stop_reason"],
                    "text": result["text"],
                    "prompt_tokens": result["prompt_tokens"],
                    "new_tokens": result["generated_tokens"],
                    "ttft": result["ttft"],
                    "total_seconds": result["total_seconds"],
                    "tokens_per_second": result["tokens_per_second"],
                    "mean_step_ms": result["mean_step_ms"],
                    "grounded": True,
                    "tool": "agent",
                    "route_via": "model",
                    "tools": names,
                    "tool_groups": result["tool_groups"],
                    "messages": result["messages"],
                    "agent_errors": result["errors"],
                    "products": _agent_products(result),
                    "pinned_facts": result.get("pinned_facts", False),
                    "router_fallback": result.get("router_fallback", False),
                    "details_added": result.get("details_added", False),
                }

        text, grounded_meta = _prompt_for_generate(
            request, engine=engine, allow_base_tools=base_tools
        )
        ids = engine.encode(engine.chat_prompt(text))
        _check_budget(engine, ids, settings.max_tokens)
        cache = engine.new_cache()

        info("generate.start", variant=request.variant, prompt_tokens=len(ids),
             max_tokens=settings.max_tokens, temperature=settings.temperature,
             grounded=grounded_meta.get("grounded"),
             tool=grounded_meta.get("tool"),
             route_via=grounded_meta.get("route_via"))
        started = time.perf_counter()
        logits = engine.forward(ids, cache)
        import mlx.core as mx

        mx.eval(logits)
        ttft = time.perf_counter() - started

        key = mx.random.key(settings.seed if settings.seed is not None else int(time.time_ns() % (2**31)))
        generated: list[int] = []
        step_times: list[float] = []
        stop = _stop_ids(engine)
        stopped_reason = None
        for _ in range(settings.max_tokens):
            key, subkey = mx.random.split(key)
            token = sample_token(logits[0, -1], settings,
                                 recent_ids=tuple(generated), key=subkey)
            if token in stop:
                break
            stopped_reason = _degenerate(generated + [token])
            if stopped_reason:
                warn("generate.loopbreak", variant=request.variant,
                     reason=stopped_reason, tokens=len(generated))
                break
            generated.append(token)
            step = time.perf_counter()
            logits = engine.forward([token], cache)
            mx.eval(logits)
            step_times.append(time.perf_counter() - step)

        total = ttft + sum(step_times)
        info("generate.done", variant=request.variant, tokens=len(generated),
             ttft_ms=round(ttft * 1e3, 1),
             tps=round(len(generated) / total, 2) if total else 0)
        target.requests += 1
        target.new_tokens += len(generated)
        return {
            "variant": request.variant,
            "stopped": stopped_reason,
            "text": engine.decode(generated),
            "prompt_tokens": len(ids),
            "new_tokens": len(generated),
            "ttft": ttft,
            "total_seconds": total,
            "tokens_per_second": len(generated) / total if total else 0.0,
            "mean_step_ms": (sum(step_times) / len(step_times) * 1e3) if step_times else 0.0,
            **grounded_meta,
        }

    @app.post("/generate/stream")
    def generate_stream(request: GenerateRequest) -> StreamingResponse:
        gate.acquire_or_429()
        acquired_model_lock = False
        try:
            model_lock.acquire()
            acquired_model_lock = True
            response = _generate_stream_impl(request)
        except BaseException:
            if acquired_model_lock:
                model_lock.release()
            gate.release()
            raise
        original_iterator = response.body_iterator

        async def guarded_iterator():
            try:
                async for chunk in original_iterator:
                    yield chunk
            finally:
                model_lock.release()
                gate.release()

        response.body_iterator = guarded_iterator()
        return response

    def _generate_stream_impl(request: GenerateRequest) -> StreamingResponse:
        from studio.inference.settings import sample_token

        settings = _settings(request)

        def frames():
            import mlx.core as mx

            target = variant_for(request.variant)
            engine = target.engine

            if _use_tool_agent(request):
                import queue
                import threading

                from studio.inference.agent import run_tool_turn

                events: queue.Queue = queue.Queue()

                def emit(event: dict) -> None:
                    events.put(event)

                def worker() -> None:
                    try:
                        result = run_tool_turn(
                            engine,
                            _agent_messages(request),
                            max_new_tokens=min(
                                max(1, request.max_tokens), 1024
                            ),
                            prompt_token_limit=(
                                MAX_REQUEST_TOKENS
                                - min(max(1, request.max_tokens), 1024)
                            ),
                            max_tool_groups=4,
                            on_event=emit,
                        )
                        events.put({"type": "__result__", "result": result})
                    except Exception as exc:
                        events.put({
                            "type": "__error__",
                            "error": f"{type(exc).__name__}: {exc}",
                        })

                yield _sse({
                    "event": "start",
                    "variant": request.variant,
                    "grounded": True,
                    "tool": "agent",
                    "route_via": "model",
                })
                threading.Thread(target=worker, daemon=True).start()
                started = time.perf_counter()
                first_ttft_ms = None
                frames_sent = 0

                while True:
                    try:
                        event = events.get(timeout=5)
                    except queue.Empty:
                        yield _sse({"event": "ping"})
                        continue

                    kind = event.get("type")
                    if kind == "content":
                        if first_ttft_ms is None:
                            first_ttft_ms = round(
                                (time.perf_counter() - started) * 1000, 1
                            )
                        yield _sse({
                            "token": event["text"],
                            "index": frames_sent,
                            "ttft_ms": (
                                first_ttft_ms if frames_sent == 0 else None
                            ),
                            "step_ms": None,
                        })
                        frames_sent += 1
                    elif kind == "tool":
                        tools = [
                            str(call.get("name", ""))
                            for call in event.get("calls", [])
                        ]
                        yield _sse({"event": "tool", "tools": tools})
                    elif kind == "__error__":
                        warn(
                            "tool.agent_failed",
                            variant=request.variant,
                            error=event["error"][:300],
                        )
                        if "prompt tokens" in event["error"]:
                            message = (
                                "This chat is too large for the model. "
                                "Start a new chat, then try again."
                            )
                        else:
                            message = (
                                "I’m sorry, I couldn’t complete that lookup. "
                                "Please try again."
                            )
                        if first_ttft_ms is None:
                            first_ttft_ms = round(
                                (time.perf_counter() - started) * 1000, 1
                            )
                        yield _sse({
                            "token": message,
                            "index": frames_sent,
                            "ttft_ms": (
                                first_ttft_ms if frames_sent == 0 else None
                            ),
                            "step_ms": None,
                        })
                        frames_sent += 1
                        yield _sse({
                            "event": "done",
                            "failed": True,
                            "frames": frames_sent,
                            "ttft_ms": first_ttft_ms,
                            "mean_step_ms": 0.0,
                            "tokens_per_second": 0.0,
                            "new_tokens": 0,
                            "messages": [],
                            "tool_groups": [],
                            "tools": [],
                            "errors": [event["error"]],
                        })
                        yield "data: [DONE]" + chr(10) + chr(10)
                        return
                    elif kind == "__result__":
                        result = event["result"]
                        if not result.get("content_streamed"):
                            text = result["text"]
                            if text:
                                if first_ttft_ms is None:
                                    first_ttft_ms = round(
                                        (time.perf_counter() - started) * 1000,
                                        1,
                                    )
                                yield _sse({
                                    "token": text,
                                    "index": frames_sent,
                                    "ttft_ms": (
                                        first_ttft_ms
                                        if frames_sent == 0
                                        else None
                                    ),
                                    "step_ms": None,
                                })
                                frames_sent += 1

                        names = _agent_tool_names(result)
                        target.requests += 1
                        target.new_tokens += int(result["generated_tokens"])
                        _record_agent_cache(target, result)
                        info(
                            "tool.stream_done",
                            variant=request.variant,
                            tools=names,
                            tokens=result["generated_tokens"],
                            prompt_tokens=result["prompt_tokens"],
                            prefilled_tokens=result["prefilled_tokens"],
                            cached_tokens=result["cached_tokens"],
                            cache_hits=result.get("cache_hits", 0),
                            cache_misses=result.get("cache_misses", 0),
                            history_dropped=result["history_dropped"],
                            pinned_facts=result.get("pinned_facts"),
                            router_fallback=result.get("router_fallback"),
                            details_added=result.get("details_added"),
                            elapsed_ms=round(
                                result["total_seconds"] * 1000, 1
                            ),
                        )
                        yield _sse({
                            "event": "done",
                            "frames": frames_sent,
                            "ttft_ms": first_ttft_ms,
                            "mean_step_ms": result["mean_step_ms"],
                            "tokens_per_second": result["tokens_per_second"],
                            "new_tokens": result["generated_tokens"],
                            "messages": result["messages"],
                            "tool_groups": result["tool_groups"],
                            "tools": names,
                            "errors": result["errors"],
                            "products": _agent_products(result),
                            "pinned_facts": result.get("pinned_facts", False),
                            "router_fallback": result.get("router_fallback", False),
                            "details_added": result.get("details_added", False),
                        })
                        yield "data: [DONE]" + chr(10) + chr(10)
                        return

            text, grounded_meta = _prompt_for_generate(
                request, engine=engine, allow_base_tools=base_tools
            )
            ids = engine.encode(engine.chat_prompt(text))
            try:
                _check_budget(engine, ids, settings.max_tokens)
            except HTTPException as exc:
                warn("stream.rejected", variant=request.variant, reason=str(exc.detail)[:90])
                yield _sse({"error": exc.detail})
                return
            cache = engine.new_cache()

            info("stream.start", variant=request.variant, prompt_tokens=len(ids),
                 max_tokens=settings.max_tokens,
                 grounded=grounded_meta.get("grounded"),
                 tool=grounded_meta.get("tool"))
            yield _sse({"event": "start", "prompt_tokens": len(ids),
                        "variant": request.variant, **grounded_meta})

            started = time.perf_counter()
            logits = engine.forward(ids, cache)
            mx.eval(logits)
            ttft = time.perf_counter() - started

            key = mx.random.key(settings.seed if settings.seed is not None else int(time.time_ns() % (2**31)))
            index = 0
            step_times: list[float] = []
            stamp = time.perf_counter()
            emitted: list[int] = []
            shown = ""
            stop = _stop_ids(engine)

            for _ in range(settings.max_tokens):
                key, subkey = mx.random.split(key)
                token = sample_token(logits[0, -1], settings,
                                     recent_ids=tuple(emitted), key=subkey)
                if token in stop:
                    break
                reason = _degenerate(emitted + [token])
                if reason:
                    warn("stream.loopbreak", variant=request.variant,
                         reason=reason, frames=len(emitted))
                    break

                step = time.perf_counter()
                logits = engine.forward([token], cache)
                mx.eval(logits)
                step_times.append(time.perf_counter() - step)

                emitted.append(token)
                # Decode the WHOLE sequence and send only the new suffix. A single
                # token can be one byte of a multi-byte character; decoding it
                # alone returns "" or a replacement glyph, which is why the
                # interface could sit "frozen" while tokens were still arriving.
                full = engine.decode(emitted)
                piece = full[len(shown):]
                shown = full
                if piece == "":
                    index += 1
                    continue
                yield _sse({
                    "token": piece,
                    "index": index,
                    "ttft_ms": round(ttft * 1e3, 1) if index == 0 else None,
                    "step_ms": round(step_times[-1] * 1e3, 1),
                })
                index += 1

            elapsed = time.perf_counter() - stamp
            info("stream.done", variant=request.variant, frames=index,
                 ttft_ms=round(ttft * 1e3, 1),
                 mean_step_ms=round(sum(step_times) / len(step_times) * 1e3, 1) if step_times else 0)
            target.requests += 1
            target.new_tokens += index
            yield _sse({
                "event": "done",
                "frames": index,
                "ttft_ms": round(ttft * 1e3, 1),
                "mean_step_ms": round(sum(step_times) / len(step_times) * 1e3, 1) if step_times else 0.0,
                "tokens_per_second": round(index / (ttft + elapsed), 2) if index else 0.0,
                "products": grounded_meta.get("products", []),
            })
            yield "data: [DONE]" + chr(10) + chr(10)

        return StreamingResponse(
            frames(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # --- lifecycle --------------------------------------------------------
    @app.post("/select")
    def select(body: dict) -> dict:
        name = (body or {}).get("name")
        if not name:
            raise HTTPException(status_code=422, detail="name is required")
        try:
            studio.select(name)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        info("model.select", name=studio.selected, loaded=studio.loaded)
        return {"selected": studio.selected, "loaded": studio.loaded}

    @app.post("/load")
    def load() -> dict:
        started = time.perf_counter()
        info("model.load", name=studio.selected)
        studio.load()
        return {"loaded": True, "seconds": round(time.perf_counter() - started, 2)}

    @app.post("/unload")
    def unload() -> dict:
        warn("model.unload", name=studio.selected)
        studio.unload()
        return {"loaded": False}

    return app
