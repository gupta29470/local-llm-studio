from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

@dataclass(frozen=True)
class ExperimentRun:
    # One matrix of runs, with everything needed to reinterpret it.

    name: str
    model: str
    prompts: tuple[str, ...]
    labels: tuple[str, ...]
    configs: tuple[dict, ...]
    cells: tuple[dict, ...]
    created_at: str
    environment: dict

    def __post_init__(self) -> None:
        if not self.cells:
            raise ValueError("an experiment needs at least one cell")
        if len(self.prompts) * len(self.configs) != len(self.cells):
            raise ValueError("cells must cover prompts x configs")

    @property
    def count(self) -> int:
        return len(self.cells)

    @property
    def mean_ttft(self) -> float:
        return sum(cell["ttft"] for cell in self.cells) / self.count

    
    @property
    def mean_tokens(self) -> float:
        return sum(cell["new_tokens"] for cell in self.cells) / self.count

    def mean_step(self) -> float:
        total, samples = 0.0, 0
        for cell in self.cells:
            for step in cell["step_times"]:
                total += step
                samples += 1
        return total / samples if samples else 0.0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "model": self.model,
            "prompts": list(self.prompts),
            "labels": list(self.labels),
            "configs": list(self.configs),
            "cells": list(self.cells),
            "created_at": self.created_at,
            "environment": self.environment,
            "summary": {
                "cells": self.count,
                "mean_ttft": self.mean_ttft,
                "mean_tokens": self.mean_tokens,
                "mean_step": self.mean_step(),
            },
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Experiment: {self.name}",
            "",
            f"Created: {self.created_at}",
            f"Model: {self.model}",
            f"Cells: {self.count}",
            "",
            "| config | prompt | tokens | ttft | text |",
            "|---|---|---|---|---|",
        ]
        for cell in self.cells:
            text = cell["text"].replace(chr(10), " ").replace("|", "/")[:40]
            prompt = cell["prompt"][:30].replace("|", "/")
            lines.append(
                f"| {cell['label']} | {prompt} | {cell['new_tokens']} | "
                f"{cell['ttft'] * 1e3:.0f}ms | {text} |"
            )

        lines += ["", "## Summary", "", "| metric | value |", "|---|---|"]
        lines.append(f"| mean ttft | {self.mean_ttft * 1e3:.0f}ms |")
        lines.append(f"| mean tokens | {self.mean_tokens:.1f} |")
        lines.append(f"| mean step | {self.mean_step() * 1e3:.1f}ms |")
        return chr(10).join(lines) + chr(10)

    def save(self, directory, stem: str | None = None) -> tuple:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        base = stem or self.name.replace(" ", "-").lower()
        json_path = target / f"{base}.json"
        md_path = target / f"{base}.md"
        json_path.write_text(json.dumps(self.to_dict(), indent=2) + chr(10))
        md_path.write_text(self.to_markdown())
        return (json_path, md_path)

def run_matrix(
    playground,
    prompts,
    configs,
    *,
    name: str = "experiment",
) -> ExperimentRun:
    # Run every prompt against every config and record all of it.
    if not prompts:
        raise ValueError("prompts must not be empty")
    if not configs:
        raise ValueError("configs must not be empty")

    labels = tuple(label for label, _ in configs)
    config_dicts = tuple(config.summary() for _, config in configs)
    cells = []

    for prompt in prompts:
        for label, config in configs:
            result = playground.run(prompt, config)
            cells.append(
                {
                    "prompt": prompt,
                    "label": label,
                    "config": config.summary(),
                    "text": result["text"],
                    "new_tokens": result["new_tokens"],
                    "ttft": result["ttft"],
                    "step_times": list(result["step_times"]),
                }
            )

    return ExperimentRun(
        name=name,
        model=str(getattr(playground.studio, "selected", "unknown")),
        prompts=tuple(prompts),
        labels=labels,
        configs=config_dicts,
        cells=tuple(cells),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        environment={
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()}",
        },
    )

def compare_experiments(a: ExperimentRun, b: ExperimentRun) -> dict:
    # Deltas, with the keys that make them incomparable.
    mismatched = []
    if set(a.prompts) != set(b.prompts):
        mismatched.append("prompts")
    if {c.get("max_tokens") for c in a.configs} != {
        c.get("max_tokens") for c in b.configs
    }:
        mismatched.append("max_tokens")
    if a.model != b.model:
        mismatched.append("model")

    return {
        "comparable": not mismatched,
        "mismatched": mismatched,
        "ttft": {
            "a": a.mean_ttft,
            "b": b.mean_ttft,
            "change_percent": (b.mean_ttft - a.mean_ttft) / a.mean_ttft * 100
            if a.mean_ttft
            else 0.0,
        },
        "tokens": {
            "a": a.mean_tokens,
            "b": b.mean_tokens,
            "change_percent": (b.mean_tokens - a.mean_tokens) / a.mean_tokens * 100
            if a.mean_tokens
            else 0.0,
        },
    }

    