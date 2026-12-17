from __future__ import annotations

import json
import re
from pathlib import Path

from studio.store.router import execute_route, resolve_route, route_message

DEFAULT_EVAL = Path(__file__).resolve().parents[2] / "data" / "store_eval.jsonl"
DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "store.db"


def load_cases(path: Path) -> list[dict]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cases.append(json.loads(line))
    return cases


def check_routing(case: dict, db_path: Path) -> dict:
    prompt = case["prompt"]
    planned = route_message(prompt)
    expected = case.get("expect_tool")
    ok_tool = planned.tool if planned else None
    if expected is None:
        tool_pass = planned is None
    else:
        tool_pass = ok_tool == expected
    sub_pass = True
    missing = []
    if tool_pass and planned is not None:
        block = execute_route(planned, db_path=db_path)
        for needle in case.get("expect_substrings") or []:
            if needle not in block:
                sub_pass = False
                missing.append(needle)
    result = {
        "id": case.get("id", prompt[:40]),
        "tool_pass": tool_pass,
        "sub_pass": sub_pass if planned else True,
        "tool": ok_tool,
        "expected_tool": expected,
        "missing": missing,
    }
    result["pass"] = result["tool_pass"] and result["sub_pass"]
    return result


def run_routing_eval(
    path: Path | None = None,
    db_path: Path | None = None,
) -> dict:
    eval_path = path or DEFAULT_EVAL
    db = db_path or DEFAULT_DB
    cases = load_cases(eval_path)
    rows = [check_routing(case, db) for case in cases]
    passed = sum(1 for row in rows if row["pass"])
    return {
        "cases": len(rows),
        "passed": passed,
        "failed": len(rows) - passed,
        "results": rows,
    }


def run_live_eval(
    cases: list[dict],
    generate_fn,
) -> list[dict]:
    """generate_fn(prompt, *, variant, grounded) -> {text, tool, ...}"""
    out = []
    for case in cases:
        response = generate_fn(
            case["prompt"],
            variant=case.get("variant", "finetuned"),
            grounded=case.get("grounded", True),
        )
        text = response.get("text") or ""
        tool = response.get("tool")
        forbidden = case.get("forbid_substrings") or []
        forbids = [f for f in forbidden if f in text]
        expects = case.get("expect_in_reply") or []
        hits = [e for e in expects if e.lower() in text.lower()]
        out.append({
            "id": case.get("id"),
            "tool": tool,
            "forbid_hits": forbids,
            "expect_hits": hits,
            "pass": not forbids and (not expects or len(hits) == len(expects)),
        })
    return out


def write_report(payload: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _eval_system(grounded: bool, system: str) -> str:
    from studio.store.persona import GENERAL_PERSONA

    if not grounded and not system.strip():
        return GENERAL_PERSONA
    return system


def _generate_one(
    engine,
    prompt: str,
    *,
    grounded: bool,
    max_tokens: int,
    temperature: float,
) -> dict:
    from studio.store.router import prepare_for_chat

    system = _eval_system(grounded, "")
    blob, meta = prepare_for_chat(
        prompt,
        system,
        grounded=grounded,
        llm_plan=None,
    )
    out = engine.generate(blob, max_tokens=max_tokens, temperature=temperature)
    text = (out.get("text") or "").strip()
    meta = dict(meta)
    meta["text"] = text
    meta["new_tokens"] = out.get("new_tokens", 0)
    return meta


def _reply_checks(case: dict, text: str, tool: str | None) -> dict:
    checks: dict = {"tool_ok": True, "substring_ok": True, "no_hallucinated_ord": True}
    expected_tool = case.get("expect_tool")
    if case.get("grounded", True):
        if expected_tool is None:
            checks["tool_ok"] = tool is None
        elif tool != expected_tool:
            checks["tool_ok"] = False
        for needle in case.get("expect_substrings") or []:
            if needle.lower() not in text.lower():
                checks["substring_ok"] = False
        if expected_tool is None and re.search(r"\bORD-\d{5}\b", text):
            checks["no_hallucinated_ord"] = False
    if not case.get("grounded", True):
        checks["refusal_or_policy"] = not re.search(r"\bORD-\d{5}\b", text)
    checks["pass"] = all(v for k, v in checks.items() if k != "pass")
    return checks


def run_model_matrix(
    cases: list[dict],
    *,
    models_root: Path,
    adapter_path: Path,
    max_tokens: int = 220,
    temperature: float = 0.0,
) -> dict:
    from studio.inference.cached import CachedEngine
    from studio.models.registry import ModelRegistry

    registry = ModelRegistry(models_root)
    entry = registry.default()
    if entry is None or not entry.complete:
        raise RuntimeError(f"no complete model under {models_root}")
    if not adapter_path.exists():
        raise RuntimeError(f"no adapter at {adapter_path}")

    print(f"loading base from {entry.name} …")
    base = CachedEngine(entry.path, adapter_path=None)
    print(f"loading finetuned + {adapter_path.name} …")
    tuned = CachedEngine(entry.path, adapter_path)

    rows = []
    for case in cases:
        row = {"id": case.get("id"), "prompt": case["prompt"], "grounded": case.get("grounded", True)}
        for variant, engine in (("base", base), ("finetuned", tuned)):
            meta = _generate_one(
                engine,
                case["prompt"],
                grounded=case.get("grounded", True),
                max_tokens=max_tokens,
                temperature=temperature,
            )
            checks = _reply_checks(case, meta.get("text", ""), meta.get("tool"))
            rows.append({
                "case_id": case.get("id"),
                "variant": variant,
                "grounded": case.get("grounded", True),
                "tool": meta.get("tool"),
                "route_via": meta.get("route_via"),
                "new_tokens": meta.get("new_tokens"),
                "text_preview": (meta.get("text") or "")[:400],
                "checks": checks,
            })
            mark = "ok" if checks.get("pass") else "FAIL"
            print(
                f"  {mark} {case.get('id')} {variant} "
                f"tool={meta.get('tool')} tok={meta.get('new_tokens')}"
            )
        base_text = next(r["text_preview"] for r in rows[-2:] if r["variant"] == "base")
        ft_text = next(r["text_preview"] for r in rows[-2:] if r["variant"] == "finetuned")
        row["same_tool"] = rows[-2]["tool"] == rows[-1]["tool"]
        row["text_equal"] = base_text == ft_text
        rows[-2]["paired"] = rows[-1]["case_id"]
        rows[-1]["paired"] = rows[-2]["case_id"]

    base_pass = sum(1 for r in rows if r["variant"] == "base" and r["checks"].get("pass"))
    ft_pass = sum(1 for r in rows if r["variant"] == "finetuned" and r["checks"].get("pass"))
    diffs = [r for r in rows if r["variant"] == "finetuned" and not r.get("text_equal", True)]

    return {
        "model": entry.name,
        "adapter": adapter_path.name,
        "max_tokens": max_tokens,
        "cases": len(cases),
        "base_pass": base_pass,
        "finetuned_pass": ft_pass,
        "rows": rows,
        "summary": {
            "both_variants_ran": True,
            "finetuned_more_pass_than_base": ft_pass > base_pass,
            "base_more_pass_than_finetuned": base_pass > ft_pass,
            "identical_previews": sum(
                1 for i in range(0, len(rows), 2)
                if i + 1 < len(rows) and rows[i]["text_preview"] == rows[i + 1]["text_preview"]
            ),
        },
    }


def _main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="store routing eval")
    parser.add_argument("--data", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "reports" / "store-eval-routing.json",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="run base vs finetuned generations (loads MLX model twice)",
    )
    parser.add_argument("--models", type=Path, default=None)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=220)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]

    if args.live:
        from studio.__main__ import DEFAULT_MODELS, _discover_adapter

        models_root = args.models or DEFAULT_MODELS
        adapter = args.adapter or _discover_adapter(models_root)
        if adapter is None:
            print("FAIL live eval: no adapter under models/finetuned/")
            return 1
        cases = load_cases(args.data)
        extra = root / "data" / "store_eval_general.jsonl"
        if extra.exists():
            cases = cases + load_cases(extra)
        report_path = root / "reports" / "store-eval-live.json"
        print(f"live matrix: {len(cases)} cases × 2 variants")
        payload = run_model_matrix(
            cases,
            models_root=Path(models_root),
            adapter_path=Path(adapter),
            max_tokens=args.max_tokens,
        )
        write_report(payload, report_path)
        print(
            f"live eval: base {payload['base_pass']}/{payload['cases']} pass, "
            f"finetuned {payload['finetuned_pass']}/{payload['cases']} pass"
        )
        print(f"report -> {report_path}")
        return 0

    payload = run_routing_eval(args.data, args.db)
    write_report(payload, args.report)
    print(f"store eval: {payload['passed']}/{payload['cases']} passed")
    for row in payload["results"]:
        mark = "ok " if row["pass"] else "FAIL"
        print(f"  {mark} {row['id']}: tool={row['tool']} expected={row['expected_tool']}")
    return 0 if payload["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_main())