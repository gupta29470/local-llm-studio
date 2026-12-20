"""
Local LLM Studio — command line entry point.

    python -m studio check          run the integration suite (fast, no server)
    python -m studio serve          start the HTTP API
    python -m studio models         list installed models
    python -m studio bench          quick throughput measurement

Everything here composes the modules under `studio/`. This is the application's
own entry point, and `check` is the one command worth running after any change.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

DEFAULT_MODELS = _PROJECT_ROOT / "models" / "pretrained"


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_check(args) -> int:
    # Run the integration suite: nine subsystems on one loaded model.
    from studio.app import Studio
    from studio.integration import report, run_checks

    studio = Studio(args.models)
    print("Local LLM Studio — integration check")
    print()

    checks = run_checks(studio)
    print(report(checks))
    studio.unload()

    return 0 if all(check.passed for check in checks) else 1


def cmd_models(args) -> int:
    # List what the registry can find.
    from studio.models.registry import ModelRegistry

    registry = ModelRegistry(args.models)
    entries = registry.entries()
    if not entries:
        print(f"no models under {args.models}")
        return 1

    print(f"models under {args.models}:")
    for entry in entries:
        status = "complete" if entry.complete else "INCOMPLETE"
        size = sum(p.stat().st_size for p in entry.path.rglob("*")
                   if p.is_file()) / 1e9
        print(f"  {entry.name:<34} {status:<11} {size:.2f} GB")
    return 0


def cmd_bench(args) -> int:
    # Measure throughput and SAVE a report the dashboard can show.
    from studio.benchmark.runner import run_benchmark
    from studio.inference.cached import CachedEngine
    from studio.serving.loadtest import run_sequential, run_static

    model_path = _resolve(args)
    engine = CachedEngine(model_path)
    engine.generate("warmup", max_tokens=1)

    prompts = ["Name a colour."] * args.requests
    sequential = run_sequential(engine, prompts, max_tokens=args.max_tokens)
    static = run_static(engine, prompts, max_tokens=args.max_tokens,
                        slots=args.slots)

    print(f"requests {args.requests}, {args.max_tokens} tokens each, "
          f"{args.slots} slots")
    print()
    print(f"  {'server':<12} {row_header()}")
    for row in (sequential, static):
        print(f"  {row['name']:<12} {row_values(row)}")
    print()
    print(f"  batching is "
          f"{static['requests_per_second'] / sequential['requests_per_second']:.2f}x "
          f"the sequential baseline")

    report = run_benchmark(
        engine,
        name=f"cli bench {args.requests}x{args.max_tokens}",
        prompt="Name a colour.",
        max_tokens=args.max_tokens,
        requests=args.requests,
        warmup=1,
    )
    from studio.serving.studio_server import REPORT_DIR

    json_path, _ = report.save(REPORT_DIR)
    print()
    print(f"  report saved -> reports/{json_path.name}")
    return 0


def row_header() -> str:
    return f"{'wall':>8} {'req/s':>8} {'tok/s':>8}"


def row_values(row) -> str:
    return (f"{row['wall']:>7.2f}s {row['requests_per_second']:>8.2f} "
            f"{row['tokens_per_second']:>8.1f}")


def _discover_adapter(models_root) -> Path | None:
    # Prefer the explicitly selected adapter, then fall back to the first
    # installed adapter for older installations without a selection file.
    base = Path(models_root).parent / "finetuned"
    if not base.exists():
        return None
    selector = base / "ACTIVE_ADAPTER"
    if selector.is_file():
        selected = selector.read_text(encoding="utf-8").strip()
        candidate = base / selected
        if candidate.is_dir() and (candidate / "adapters.safetensors").exists():
            return candidate
    for candidate in sorted(base.iterdir()):
        if candidate.is_dir() and (candidate / "adapters.safetensors").exists():
            return candidate
    return None


PROBE_PROMPTS = (
    "Do you ship to India?",
    "Compare a stainless steel pan with a non-stick pan.",
    "Write a haiku about compilers.",
)


def _probe_generation(model, tokenizer, prompts, max_tokens: int = 24) -> list:
    # Greedy sample text, the way the server will. Loss alone cannot show a
    # collapsed model: this run produced eval loss 0.0051 and output '?????'.
    import mlx.core as mx

    from studio.prompting import build_prompt

    results = []
    for prompt in prompts:
        ids = tokenizer.encode(build_prompt(tokenizer, prompt))
        cache = model.make_cache() if hasattr(model, "make_cache") else None

        logits = model(mx.array([ids]), cache=cache) if cache is not None \
            else model(mx.array([ids]))
        mx.eval(logits)

        generated = []
        for _ in range(max_tokens):
            token = int(mx.argmax(logits[0, -1]))
            if token == tokenizer.eos_token_id:
                break
            generated.append(token)
            logits = model(mx.array([[token]]), cache=cache)
            mx.eval(logits)

        results.append((prompt, tokenizer.decode(generated)))
    return results


def cmd_finetune(args) -> int:
    # Train a LoRA adapter from prompt/response pairs or native Gemma tool
    # conversations. Tool rows are masked around tool responses; no example is
    # silently cropped to fit the sequence length.
    import time

    from studio.models.loader import load_model
    from studio.training.datasets import (
        ConversationExample,
        load_jsonl,
        split,
        stats,
    )
    from studio.training.lora import LoraConfig, apply_lora, save_adapter, train_lora
    from studio.training.selection import (
        SelectionState,
        evaluate_loss,
        promote,
        write_report,
    )
    from studio.training.tokenize import encode_dataset_report

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"no dataset at {data_path}")

    examples = load_jsonl(data_path)
    if not examples:
        raise SystemExit(f"{data_path} has no usable examples")
    report = stats(examples)
    conversation_mode = any(
        isinstance(example, ConversationExample) for example in examples
    )

    eval_path = Path(args.eval_data) if getattr(args, "eval_data", None) else None
    eval_is_sibling = False
    if (
        eval_path is None
        and conversation_mode
        and data_path.name == "train.jsonl"
    ):
        sibling = data_path.with_name("validation.jsonl")
        if sibling.exists():
            eval_path = sibling
            eval_is_sibling = True

    if eval_path is not None:
        if not eval_path.exists():
            raise SystemExit(f"no evaluation dataset at {eval_path}")
        evaluation = load_jsonl(eval_path)
        if not evaluation:
            raise SystemExit(f"{eval_path} has no usable examples")
        train = examples
        split_label = (
            f"official validation {eval_path}"
            if eval_is_sibling
            else f"eval file {eval_path}"
        )
    else:
        parts = split(
            examples,
            val_frac=args.eval_share / 100.0,
            test_frac=0.0,
            seed=args.seed,
        )
        train, evaluation = parts["train"], parts["val"]
        split_label = f"{args.eval_share}% split"

    conversation_mode = conversation_mode or any(
        isinstance(example, ConversationExample) for example in evaluation
    )
    max_seq_len = getattr(args, "max_seq_len", None)
    if max_seq_len is None:
        max_seq_len = 4096 if conversation_mode else 512

    print(f"dataset    {data_path}  ({len(examples):,} examples)")
    print(
        f"split      {len(train):,} train / {len(evaluation):,} eval"
        f"  [{split_label}]"
    )
    print(
        "format     "
        + ("tool conversations" if conversation_mode else "prompt/response")
    )
    print(f"prompt     {report.get('prompt_chars', {})}")
    print(f"response   {report.get('response_chars', {})}")
    if report.get("kinds"):
        print(f"kinds      {report.get('kinds')}")
    if report.get("tool_calls"):
        print(
            f"tool calls {report.get('tool_calls'):,}  "
            f"responses {report.get('tool_responses'):,}"
        )
    print(f"max len    {max_seq_len} tokens")
    print()

    model_path = _resolve(args)
    if getattr(args, "dry_run", False):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        encoded, skipped = encode_dataset_report(
            tokenizer, train, max_seq_len=max_seq_len
        )
        eval_encoded, eval_skipped = encode_dataset_report(
            tokenizer, evaluation, max_seq_len=max_seq_len
        )
        print(
            f"dry-run    {len(encoded):,} train encoded / "
            f"{len(skipped):,} skipped"
        )
        print(
            f"dry-run    {len(eval_encoded):,} eval encoded / "
            f"{len(eval_skipped):,} skipped"
        )
        if skipped:
            first = skipped[0]
            print(
                f"skipped    {first['id']} — {first['reason']} "
                f"({len(skipped):,} total)"
            )
        if eval_skipped:
            first = eval_skipped[0]
            print(
                f"eval skip  {first['id']} — {first['reason']} "
                f"({len(eval_skipped):,} total)"
            )
        return 0

    print(f"model      {model_path.name}")
    model, tokenizer = load_model(model_path)

    config = LoraConfig(
        rank=args.rank,
        num_layers=args.layers,
        learning_rate=args.lr,
        iters=args.iters,
        batch_size=args.batch_size,
        max_seq_len=max_seq_len,
        seed=args.seed,
    )
    model.freeze()
    trained = apply_lora(model, config)
    print(
        f"lora       {trained:,} trainable parameters "
        f"(rank {config.rank}, {config.num_layers} layers)"
    )
    print(
        f"schedule   {config.iters} iterations, batch {config.batch_size}, "
        f"lr {config.effective_learning_rate:.2e}"
    )

    encoded, skipped = encode_dataset_report(
        tokenizer, train, max_seq_len=config.max_seq_len
    )
    if not encoded:
        raise SystemExit("no training examples fit max_seq_len")
    if skipped:
        first = skipped[0]
        print(
            f"skipped    {len(skipped):,} train examples did not fit "
            f"{config.max_seq_len} tokens; first {first['id']} — "
            f"{first['reason']}"
        )

    checkpoints = args.eval_every > 0 and bool(evaluation)
    eval_encoded, eval_skipped = (
        encode_dataset_report(
            tokenizer, evaluation, max_seq_len=config.max_seq_len
        )
        if checkpoints
        else ([], [])
    )
    if eval_skipped:
        first = eval_skipped[0]
        print(
            f"skipped    {len(eval_skipped):,} eval examples did not fit "
            f"{config.max_seq_len} tokens; first {first['id']} — "
            f"{first['reason']}"
        )
    if checkpoints and not eval_encoded:
        raise SystemExit("no evaluation examples fit max_seq_len")
    print(
        f"encoded    {len(encoded):,} train / {len(eval_encoded):,} eval "
        "examples"
    )
    if checkpoints:
        print(
            f"selection  eval every {args.eval_every} steps on "
            f"{min(args.eval_samples, len(eval_encoded))} held-out examples, "
            f"patience {args.patience}"
        )
    else:
        print("selection  off — keeping final weights (fixed iterations)")
    print()

    target = Path(args.models).parent / "finetuned" / args.name
    partial = target.parent / f".{args.name}.partial"
    state = SelectionState(patience=args.patience, min_delta=args.min_delta)

    def on_step(step: int, train_loss: float) -> bool:
        # Runs inside the training loop. Returns True to stop training.
        if not checkpoints:
            return False
        last = step >= config.iters - 1
        if step % args.eval_every != 0 and not last:
            return False

        eval_loss = evaluate_loss(
            model, eval_encoded, limit=args.eval_samples, seed=config.seed
        )
        improved = state.record(step, eval_loss)
        verdict = "best" if improved else f"miss {state.misses}/{state.patience}"
        print(
            f"    eval  step {step:>5}  train {train_loss:.4f}  "
            f"eval {eval_loss:.4f}  {verdict}"
        )

        for prompt, text in _probe_generation(model, tokenizer, PROBE_PROMPTS):
            shown = text.replace(chr(10), " ")[:70]
            print(f"      probe  {prompt[:34]!r:<38} -> {shown!r}")

        if improved:
            save_adapter(model, partial, config)
        return state.should_stop()

    started = time.perf_counter()
    losses = train_lora(
        model,
        encoded,
        config,
        log_every=args.log_every,
        on_step=on_step,
    )
    elapsed = time.perf_counter() - started

    print()
    print(f"trained    {len(losses)} steps in {elapsed:.1f}s")
    if losses:
        print(
            f"loss       first {losses[0]:.4f}  last {losses[-1]:.4f}  "
            f"min {min(losses):.4f}"
        )

    if state.best_step >= 0:
        path = promote(partial, target)
        print(
            f"kept       weights from step {state.best_step} "
            f"(eval {state.best_loss:.4f})"
        )
    else:
        # Never evaluated (or no finite eval loss): fall back to final weights.
        state.best_step = len(losses) - 1
        state.reason = "no evaluation performed; kept final weights"
        path = save_adapter(model, target, config)

    report_path = write_report(
        target.with_name(target.name + ".report.json"),
        state.report(total_steps=len(losses), cap=config.iters),
    )
    print(f"saved      {path}")
    print(f"report     {report_path}")
    print(f"stop       {state.reason}")
    print()
    print("serve it with:")
    print(f"  python -m studio serve --adapter {path}")
    return 0


def cmd_tool_eval(args) -> int:
    # Evaluate native tool calls with generation, tool execution, and scoring.
    from studio.evaluation.tool_calls import run

    model_path = _resolve(args)
    return run(args, model_path)


def cmd_store_rebuild(args) -> int:
    from studio.store.build import build

    stats = build(args.out)
    print(f"store rebuilt: {args.out}")
    print(
        f"  products={stats.get('products')} orders={stats.get('orders')} "
        f"customers={stats.get('customers')}"
    )
    return 0


def cmd_store_eval(args) -> int:
    from pathlib import Path

    from studio.store.eval import (
        load_cases,
        run_model_matrix,
        run_routing_eval,
        write_report,
    )

    if args.live:
        adapter = args.adapter
        if adapter is None:
            adapter = _discover_adapter(args.models)
        if adapter is None:
            print("FAIL store-eval --live: no adapter (use --adapter)")
            return 1
        project = Path(__file__).resolve().parents[1]
        cases = load_cases(Path(args.data))
        extra = project / "data" / "store_eval_general.jsonl"
        if extra.exists():
            cases = cases + load_cases(extra)
        report = Path("reports/store-eval-live.json")
        print(f"live eval: {len(cases)} prompts × base + finetuned …")
        payload = run_model_matrix(
            cases,
            models_root=Path(args.models),
            adapter_path=Path(adapter),
            max_tokens=args.max_tokens,
        )
        write_report(payload, report)
        print(
            f"base {payload['base_pass']}/{payload['cases']} · "
            f"finetuned {payload['finetuned_pass']}/{payload['cases']} -> {report}"
        )
        return 0

    payload = run_routing_eval(Path(args.data), Path(args.db))
    write_report(payload, Path(args.report))
    print(f"store eval: {payload['passed']}/{payload['cases']} passed -> {args.report}")
    for row in payload["results"]:
        mark = "ok " if row["pass"] else "FAIL"
        print(f"  {mark} {row['id']}")
    return 0 if payload["failed"] == 0 else 1


def cmd_store_sft(args) -> int:
    from studio.store.build_grounded_sft import build_dataset, default_prompts

    count = build_dataset(default_prompts())
    print(f"grounded SFT rows: {count} -> data/grounded_sft.jsonl")
    return 0


def cmd_serve(args) -> int:
    # Start the product HTTP server: interface, API, streaming.
    import uvicorn

    from studio.app import Studio
    from studio.serving.studio_server import build_app

    # Fail fast on a busy port: loading the model takes seconds and would be
    # wasted. uvicorn calls sys.exit() on bind failure, so its error never
    # reaches an except clause here.
    import socket

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind((args.host, args.port))
    except OSError:
        print(f"port {args.port} is already in use.")
        print(f"  something is serving http://{args.host}:{args.port} — open it,")
        print(f"  or use another port:")
        print(f"    python -m studio serve --port {args.port + 1}")
        return 1
    finally:
        probe.close()

    # The BASE studio must NOT carry the adapter: build_app derives the
    # finetuned variant from it. Passing the adapter here made both variants
    # the same engine, which is why they produced identical output.
    # Default to the fine-tuned adapter if one is installed, so a plain
    # `python -m studio serve` gives both variants without a flag.
    adapter = args.adapter
    if adapter is None and not args.no_adapter:
        adapter = _discover_adapter(args.models)
    args.adapter = str(adapter) if adapter else None

    studio = Studio(args.models)
    if args.model:
        path = Path(args.model)
        if not path.exists():
            raise SystemExit(f"no model at {path}")
        studio._model_path = path
        studio.selected = path.name
    else:
        studio.select()

    from studio.serving.logbus import info as _log_info

    _log_info("cli.serve",
              adapter=Path(args.adapter).name if args.adapter else None,
              models=str(args.models),
              port=args.port)

    if args.adapter:
        print(f"adapter found: {Path(args.adapter).name} (base + finetuned)")
    else:
        print("adapter: none installed — base model only")
    if args.base_tools:
        print("base tools: enabled for this run "
              "(evaluation-only; Base uses the store agent)")
    print(f"loading {studio.selected} ...")
    studio.load()

    app = build_app(studio, args.adapter, base_tools=args.base_tools)

    # Load the fine-tuned variant now, not on the first click. It costs another
    # 4.2 GB but removing the 8-second pause mid-conversation is worth it.
    if args.adapter and not args.lazy:
        print(f"loading finetuned variant ({Path(args.adapter).name}) ...")
        try:
            tuned = app.state.variant_for("finetuned")
        except Exception as exc:
            print(f"  finetuned variant failed to load: {exc}")
            print("  the app will still serve the base model")
        else:
            try:
                print("warming tool prompt prefix ...")
                from studio.inference.agent import warm_tool_prefix

                count = warm_tool_prefix(tuned.engine)
                print(f"  tool prefix ready ({count} tokens)")
            except Exception as exc:
                print(f"  tool prefix warmup failed: {exc}")

    print(f"starting on http://{args.host}:{args.port}")
    print(f"  GET  /                 the interface")
    print(f"  GET  /health /stats /models /system /reports")
    print(f"  POST /generate /generate/stream")
    print()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")

    studio.unload()
    return 0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _resolve(args) -> Path:
    # The model path from --model, or the registry's default.
    if args.model:
        path = Path(args.model)
        if not path.exists():
            raise SystemExit(f"no model at {path}")
        return path

    from studio.models.registry import ModelRegistry

    entry = ModelRegistry(args.models).default()
    if entry is None:
        raise SystemExit(f"no complete model under {args.models}")
    return entry.path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m studio",
        description="Local LLM Studio",
    )
    parser.add_argument("--models", default=str(DEFAULT_MODELS),
                        help="directory containing model folders")

    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="run the integration suite")
    check.set_defaults(func=cmd_check)

    models = sub.add_parser("models", help="list installed models")
    models.set_defaults(func=cmd_models)

    bench = sub.add_parser("bench", help="quick throughput measurement")
    bench.add_argument("--model", default=None)
    bench.add_argument("--requests", type=int, default=8)
    bench.add_argument("--max-tokens", type=int, default=4)
    bench.add_argument("--slots", type=int, default=4)
    bench.set_defaults(func=cmd_bench)

    finetune = sub.add_parser("finetune", help="train a LoRA adapter")
    finetune.add_argument(
        "--data",
        default="data/datasets/ecom-lora-v2.1/train.jsonl",
        help="training JSONL (default: canonical ecom-lora-v2.1 train split)",
    )
    finetune.add_argument(
        "--eval-data",
        default=None,
        help="explicit eval JSONL; v2.1 train.jsonl defaults to sibling validation.jsonl",
    )
    finetune.add_argument("--model", default=None)
    finetune.add_argument("--name", default="ecom-lora")
    finetune.add_argument("--iters", type=int, default=600)
    finetune.add_argument("--batch-size", type=int, default=8)
    finetune.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="max tokens per example (default: 512 prompt/response, 4096 tool conversations)",
    )
    finetune.add_argument("--rank", type=int, default=8)
    finetune.add_argument("--layers", type=int, default=8)
    finetune.add_argument("--lr", type=float, default=1e-5)
    finetune.add_argument("--seed", type=int, default=0)
    finetune.add_argument(
        "--eval-share",
        type=int,
        default=10,
        help="validation share used only when no official/explicit eval file is available",
    )
    finetune.add_argument("--log-every", type=int, default=50)
    finetune.add_argument("--eval-every", type=int, default=1000,
                          help="evaluate every N steps; 0 disables selection")
    finetune.add_argument("--eval-samples", type=int, default=128,
                          help="held-out examples per check")
    finetune.add_argument("--patience", type=int, default=3,
                          help="stop after N checks without improvement")
    finetune.add_argument("--min-delta", type=float, default=1e-3,
                          help="smallest eval improvement that counts")
    finetune.add_argument(
        "--dry-run",
        action="store_true",
        help="load and safely tokenize the data, then exit without loading the model or training",
    )
    finetune.set_defaults(func=cmd_finetune)

    tool_eval = sub.add_parser(
        "tool-eval",
        help="evaluate native Gemma tool calling on the v2.1 dataset",
    )
    from studio.evaluation.tool_calls import add_arguments as add_tool_eval_arguments
    add_tool_eval_arguments(tool_eval)
    tool_eval.set_defaults(func=cmd_tool_eval)

    store_rebuild = sub.add_parser("store-rebuild", help="rebuild data/store.db")
    store_rebuild.add_argument(
        "--out",
        default="data/store.db",
        help="sqlite path (default: data/store.db)",
    )
    store_rebuild.set_defaults(func=cmd_store_rebuild)

    store_eval = sub.add_parser("store-eval", help="routing eval for grounded store")
    store_eval.add_argument("--data", default="data/store_eval.jsonl")
    store_eval.add_argument("--db", default="data/store.db")
    store_eval.add_argument("--report", default="reports/store-eval-routing.json")
    store_eval.add_argument(
        "--live",
        action="store_true",
        help="base vs finetuned MLX generations (slow; needs adapter)",
    )
    store_eval.add_argument("--adapter", default=None)
    store_eval.add_argument("--max-tokens", type=int, default=220)
    store_eval.set_defaults(func=cmd_store_eval)

    store_sft = sub.add_parser(
        "store-sft",
        help="build data/grounded_sft.jsonl for Phase D fine-tune",
    )
    store_sft.set_defaults(func=cmd_store_sft)

    serve = sub.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--model", default=None)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--adapter", default=None,
                       help="path to a LoRA adapter directory")
    serve.add_argument("--no-adapter", action="store_true",
                       help="ignore installed adapters (base model only)")
    serve.add_argument("--lazy", action="store_true",
                       help="load the finetuned variant on first use instead "
                            "of at startup (saves 4.2 GB until used)")
    serve.add_argument("--base-tools", action="store_true",
                       help="evaluation only: give the Base variant the same "
                            "store tools and system prompt as Finetuned")
    serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
