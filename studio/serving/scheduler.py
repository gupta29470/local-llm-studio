from __future__ import annotations

from dataclasses import dataclass

POLICIES = ("fcfs", "shortest", "priority")

@dataclass(frozen=True)
class Job:
    # One queued request with everything a policy might rank on.

    id: int
    arrived_at: float
    cost: int = 8
    priority: int = 0

    def __post_init__(self) -> None:
        if self.id < 0:
            raise ValueError("id must be >= 0")
        if self.arrived_at < 0:
            raise ValueError("arrived_at must be >= 0")
        if self.cost < 1:
            raise ValueError("cost must be >= 1")

def rank(job: Job, policy: str, now: float) -> tuple:
    # Sort key for one policy. Ties break on arrival, then id.
    if policy == "fcfs":
        return (job.arrived_at, job.id)
    if policy == "shortest":
        return (job.cost, job.arrived_at, job.id)
    if policy == "priority":
        return (-job.priority, job.arrived_at, job.id)
    raise ValueError(f"unknown policy {policy!r}")

def simulate(
    jobs,
    *,
    policy: str = "fcfs",
    batch_size: int = 2,
    step_seconds: float = 0.05,
) -> dict:
    # Run a stream through a batcher that orders by `policy`.
    if not jobs:
        raise ValueError("jobs must not be empty")
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if step_seconds <= 0:
        raise ValueError("step_seconds must be > 0")

    pending = list(jobs)
    clock = min(job.arrived_at for job in jobs)
    records = []

    while pending:
        ready = [job for job in pending if job.arrived_at <= clock]
        if not ready:
            clock = min(job.arrived_at for job in pending)
            continue

        ready.sort(key=lambda job: rank(job, policy, clock))
        batch = ready[:batch_size]
        chosen = {job.id for job in batch}
        pending = [job for job in pending if job.id not in chosen]

        started = clock
        steps = max(job.cost for job in batch)
        clock += steps * step_seconds

        for job in batch:
            records.append(
                {
                    "id": job.id,
                    "priority": job.priority,
                    "cost": job.cost,
                    "arrived_at": job.arrived_at,
                    "started_at": started,
                    "finished_at": clock,
                    "queue_wait": started - job.arrived_at,
                    "service_time": clock - started,
                    "turnaround": clock - job.arrived_at,
                }
            )

    return {"policy": policy, "records": records}

def summarize(result) -> dict:
    # Aggregates, including the tail that exposes starvation.
    records = result["records"]
    if not records:
        raise ValueError("nothing to summarise")

    waits = sorted(record["queue_wait"] for record in records)
    turnarounds = sorted(record["turnaround"] for record in records)
    count = len(records)

    slowest = max(records, key=lambda record: record["cost"])

    return {
        "policy": result["policy"],
        "requests": count,
        "mean_wait": sum(waits) / count,
        "p50_wait": waits[count // 2],
        "p95_wait": waits[min(count - 1, int(0.95 * count))],
        "max_wait": waits[-1],
        "mean_turnaround": sum(turnarounds) / count,
        "longest_job_wait": slowest["queue_wait"],
        "longest_job_id": slowest["id"],
    }


def compare_policies(jobs, **kwargs) -> list[dict]:
    # Summaries for every policy on the same stream.
    return [summarize(simulate(jobs, policy=policy, **kwargs))
            for policy in POLICIES]