from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"

@dataclass(frozen=True)
class Check:
    # One subsystem, what it was asked to do, and what happened.

    name: str
    passed: bool
    detail: str

    def line(self) -> str:
        mark = "ok  " if self.passed else "FAIL"
        return f"  {mark} {self.name:<14} {self.detail}"

def run_checks(studio) -> list:
    # Exercise every subsystem that a user could touch.
    checks = []

    def record(name, fn):
        try:
            detail = fn()
            checks.append(Check(name, True, detail or "ok"))
        except Exception as exc:
            checks.append(Check(name, False, f"{type(exc).__name__}: {exc}"[:90]))
        return checks[-1].passed

    def registry_check():
        installed = studio.models()
        complete = [item for item in installed if item["complete"]]
        if not complete:
            raise RuntimeError("no complete model")
        return f"{len(complete)} complete of {len(installed)}"

    def studio_check():
        studio.load()
        stats = studio.stats()
        if not stats["loaded"]:
            raise RuntimeError("studio did not load")
        return f"active {stats['memory']['active_gb']:.2f} GB"
    
    def generation_check():
        result = studio.generate("Say hi.", max_tokens=4)
        if result["new_tokens"] < 1:
            raise RuntimeError("no tokens produced")
        return f"{result['new_tokens']} tokens, {result['ttft'] * 1e3:.0f} ms TTFT"

    def prefix_check():
        system = "You are a support assistant. Be brief. " * 6
        first = studio.generate("What is returns?", max_tokens=2,
                                system_prompt=system)
        second = studio.generate("What is shipping?", max_tokens=2,
                                 system_prompt=system)
        if second["cached_tokens"] <= 0:
            raise RuntimeError("no prefix reused")
        return f"{second['cached_tokens']} tokens reused"

    def tooling_check():
        from studio.tooling import TOOLS, parse_tool_calls, execute_tool

        if len(TOOLS) != 6:
            raise RuntimeError(f"expected 6 ecommerce tools, got {len(TOOLS)}")
        calls = parse_tool_calls(
            "<|tool_call>call{list_orders{customer_id:5}}<tool_call|>"
            "<|tool_call>call{list_refunds{customer_id:5}}<tool_call|>"
        )
        if [call["name"] for call in calls] != ["list_orders", "list_refunds"]:
            raise RuntimeError(f"unexpected parsed calls: {calls}")
        name, result = execute_tool("get_order", {"order_ref": "ORD-40212"})
        if name != "get_order" or not result:
            raise RuntimeError("store lookup returned no order")
        from studio.inference.agent import (
            _format_answer_details,
            _prepare_history,
            _safe_router_fallback,
        )

        old_turn = [
            {"role": "user", "content": "old question"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "get_order",
                        "arguments": {"order_ref": "ORD-40212"},
                    }
                }],
                "tool_responses": [{"name": "get_order", "response": result}],
            },
            {"role": "assistant", "content": "old final answer"},
        ]
        prepared, facts = _prepare_history(old_turn + [
            {"role": "user", "content": "follow-up one"},
            {"role": "assistant", "content": "answer one"},
            {"role": "user", "content": "follow-up two"},
            {"role": "assistant", "content": "answer two"},
            {"role": "user", "content": "new question"},
        ])
        if [message["role"] for message in prepared] != [
            "system", "user", "assistant", "user", "assistant",
            "user", "assistant", "user",
        ]:
            raise RuntimeError(f"history compaction failed: {prepared}")
        if prepared[2]["content"] != "old final answer":
            raise RuntimeError("history compaction lost the final answer")
        if any(message.get("tool_calls") for message in prepared):
            raise RuntimeError("history compaction kept old tool calls")
        if "Order ORD-40212" in facts:
            raise RuntimeError("stale old order fact leaked into the current context")
        recent_prepared, recent_facts = _prepare_history(old_turn + [
            {"role": "user", "content": "follow-up one"},
        ])
        if "Order ORD-40212" not in recent_facts:
            raise RuntimeError("pinned recent order fact missing")
        first_item = (result.get("items") or [{}])[0].get("name")
        details = _format_answer_details([{
            "calls": [{
                "name": "get_order",
                "arguments": {"order_ref": "ORD-40212"},
            }],
            "responses": [{"name": "get_order", "response": result}],
        }])
        if "Details from the store" not in details or not first_item or first_item not in details:
            raise RuntimeError("deterministic answer details missing")
        _, product = execute_tool("get_product", {"sku": "BEA-ESS-ESS-001"})
        if not product or not product.get("images") or not product.get("description"):
            raise RuntimeError("full product record missing images/description")
        if "thumbnail" not in product or "title" not in product:
            raise RuntimeError("full product record missing API fields")
        from studio.store.tools import search_products
        from studio.serving.studio_server import _agent_products

        search_result = search_products(query="mascara")
        if not search_result.get("products"):
            raise RuntimeError("free-text product search returned no results")
        search_cards = _agent_products({
            "tool_groups": [{
                "responses": [{
                    "name": "search_products",
                    "response": search_result,
                }],
            }],
        })
        if [card.get("sku") for card in search_cards] != [
            product.get("sku") for product in search_result["products"]
        ]:
            raise RuntimeError("search results did not reach product cards")
        if not any(message.get("tool_calls") for message in _prepare_history(
            old_turn + [{"role": "user", "content": "new question"}]
        )[0]):
            raise RuntimeError("recent tool transcript was not retained")
        if _safe_router_fallback("Can you check ORD-40212?") is None:
            raise RuntimeError("explicit order fallback missing")
        refund_route = _safe_router_fallback("customer 93 refunds")
        if refund_route is None or "days" in refund_route.arguments:
            raise RuntimeError("refund fallback kept the 30-day default")
        return "6 tools, syntax repair, pinned facts, fallback, detail block"

    def playground_check():
        from studio.playground import Playground, PlaygroundConfig

        playground = Playground(studio)
        config = PlaygroundConfig(max_tokens=3, temperature=0.0)
        a = playground.run("Say hi.", config)
        b = playground.run("Say hi.", config)
        if a["text"] != b["text"]:
            raise RuntimeError("greedy output not reproducible")
        return f"greedy reproducible ({a['new_tokens']} tokens)"
    
    def validation_check():
        from studio.inference.settings import GenerationSettings

        rejected = 0
        for bad in ({"max_tokens": 0}, {"temperature": -1.0},
                    {"top_p": 1.5}, {"top_k": 0}):
            try:
                GenerationSettings(**bad)
            except ValueError:
                rejected += 1
        if rejected != 4:
            raise RuntimeError(f"only {rejected}/4 rejected")
        return "4 impossible settings refused"

    def experiment_check():
        from studio.experiments import run_matrix
        from studio.playground import Playground, PlaygroundConfig

        playground = Playground(studio)
        run = run_matrix(
            playground,
            ["Say hi."],
            [("greedy", PlaygroundConfig(max_tokens=2, temperature=0.0))],
            name="integration",
        )
        if run.count != 1:
            raise RuntimeError(f"{run.count} cells")
        return f"{run.count} cell, {run.mean_ttft * 1e3:.0f} ms mean TTFT"

    def dashboard_check():
        from studio.dashboard import discover

        if not REPORT_DIR.exists():
            return "no reports directory yet"
        found = discover(REPORT_DIR)
        return f"{found['count']} reports, {len(found['problems'])} problems"

    def server_check():
        from studio.serving.server import ModelServer, ServerState

        class Stub:
            model_path = "stub"

            def load(self):
                return 0.0

            def warmup(self):
                return 0.0

            def unload(self):
                return 0.0

            def report(self):
                return {}

        server = ModelServer("stub", loader=lambda *a: Stub())
        server.start()
        if server.state is not ServerState.READY:
            raise RuntimeError(f"state {server.state}")
        server.shutdown()
        if server.state is not ServerState.STOPPED:
            raise RuntimeError("did not stop")
        return "READY then STOPPED"

    record("registry", registry_check)
    record("studio", studio_check)
    if checks[-1].passed:
        record("generation", generation_check)
        record("prefix cache", prefix_check)
        record("playground", playground_check)
        record("experiments", experiment_check)
    record("validation", validation_check)
    record("tooling", tooling_check)
    record("dashboard", dashboard_check)
    record("server", server_check)

    return checks

def report(checks) -> str:
    # A readable summary of the whole suite.
    if not checks:
        raise ValueError("no checks to report")

    passed = sum(1 for check in checks if check.passed)
    lines = [check.line() for check in checks]
    lines.append("")
    lines.append(f"  {passed}/{len(checks)} subsystems passed")
    if passed != len(checks):
        failed = [check.name for check in checks if not check.passed]
        lines.append(f"  failed: {', '.join(failed)}")
    return chr(10).join(lines)
