from __future__ import annotations

import json
from pathlib import Path

def classify(payload: dict) -> str:
    # Which report format this is, by its keys.
    if "cells" in payload and "labels" in payload:
        return "experiment"
    if "metrics" in payload and "config" in payload:
        return "benchmark"
    return "unknown"

def normalize(payload: dict, source: str) -> dict:
    # One row for the dashboard, whatever the format.
    kind = classify(payload)
    if kind == "unknown":
        raise ValueError(f"{source}: unrecognised report format")

    row = {
        "kind": kind,
        "source": source,
        "name": payload.get("name", "unnamed"),
        "created_at": payload.get("created_at", ""),
        "model": payload.get("model") or payload.get("config", {}).get("model", ""),
        "metric_name": "",
        "metric_value": None,
    }

    if kind == "benchmark":
        metrics = payload.get("metrics", {})
        ttft = metrics.get("ttft", {})
        row["metric_name"] = "tokens_per_second"
        row["metric_value"] = payload.get("config", {}).get("tokens_per_second")
        row["ttft_mean"] = ttft.get("mean")
    else:
        summary = payload.get("summary", {})
        row["metric_name"] = "mean_ttft"
        row["metric_value"] = summary.get("mean_ttft")
        row["ttft_mean"] = summary.get("mean_ttft")

    return row

def discover(root: str | Path) -> dict:
    # Every report under root, newest first, plus any problems.
    base = Path(root)
    rows = []
    problems = []

    if not base.exists():
        return {"rows": [], "problems": [f"{base} does not exist"], "count": 0}

    for path in sorted(base.glob("*.json")):
        try:
            payload = json.loads(path.read_text())
            if not isinstance(payload, dict):
                raise ValueError("not a JSON object")
            rows.append(normalize(payload, path.name))
        except Exception as exc:
            problems.append(f"{path.name}: {str(exc)[:60]}")

    rows.sort(key=lambda row: row["created_at"], reverse=True)
    return {"rows": rows, "problems": problems, "count": len(rows)}

def render_markdown(rows) -> str:
    # One table over every report.
    if not rows:
        raise ValueError("nothing to render")

    lines = [
        "| kind | name | created | model | metric | value |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        value = row["metric_value"]
        shown = f"{value:.2f}" if isinstance(value, (int, float)) else "-"
        model = str(row["model"]).rsplit("/", 1)[-1][:22]
        lines.append(
            f"| {row['kind']} | {row['name'][:26]} | {row['created_at'][:19]} "
            f"| {model} | {row['metric_name']} | {shown} |"
        )
    return chr(10).join(lines)


def trend(rows, kind: str, *, metric: str | None = None) -> list:
    # Oldest-first series of one metric for one kind.
    if kind not in ("benchmark", "experiment"):
        raise ValueError("kind must be 'benchmark' or 'experiment'")

    series = [
        (row["created_at"], row["metric_value"])
        for row in rows
        if row["kind"] == kind and row["metric_value"] is not None
        and (metric is None or row["metric_name"] == metric)
    ]
    series.sort(key=lambda pair: pair[0])
    return series