from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class Arrival:
    # One request in a stream.

    id: int
    arrived_at: float
    cost: int = 8

    def __post_init__(self) -> None:
        if self.id < 0:
            raise ValueError("id must be >= 0")
        if self.arrived_at < 0:
            raise ValueError("arrived_at must be >= 0")
        if self.cost < 1:
            raise ValueError("cost must be >= 1")

class RequestQueue:
    # A waiting line with arrival timestamps.

    def __init__(self) -> None:
        self._pending: list[Arrival] = []
        self.admitted = 0
        self.rejected = 0

    def push(self, arrival: Arrival) -> None:
        self._pending.append(arrival)

    def __len__(self) -> int:
        return len(self._pending)

    @property
    def empty(self) -> bool:
        return not self._pending

    def pop_batch(self, size: int, now: float) -> list[Arrival]:
        # Take up to `size` arrivals that have already arrived.
        if size < 1:
            raise ValueError("size must be >= 1")

        ready = [item for item in self._pending if item.arrived_at <= now]
        ready.sort(key=lambda item: (item.arrived_at, item.id))
        chosen = ready[:size]
        chosen_ids = {item.id for item in chosen}
        self._pending = [
            item for item in self._pending if item.id not in chosen_ids
        ]
        self.admitted += len(chosen)
        return chosen

    def next_arrival_at(self):
        # The earliest pending arrival time, or None.
        if not self._pending:
            return None
        return min(item.arrived_at for item in self._pending)

def simulate_static(
    arrivals,
    *,
    batch_size: int = 4,
    step_seconds: float = 0.05,
) -> dict:
    # Run a stream through a fixed-size batcher.
    if not arrivals:
        raise ValueError("arrivals must not be empty")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if step_seconds <= 0:
        raise ValueError("step_seconds must be > 0")

    queue = RequestQueue()
    for item in arrivals:
        queue.push(item)
    
    clock = min(item.arrived_at for item in arrivals)
    records = []
    slot_steps = 0
    useful_steps = 0

    while True:
        batch = queue.pop_batch(batch_size, clock)
        if not batch:
            upcoming = queue.next_arrival_at()
            if upcoming is None:
                break
            clock = max(clock, upcoming)
            continue

        batch_started = clock
        remaining = {item.id: item.cost for item in batch}
        steps = 0

        while any(value > 0 for value in remaining.values()):
            steps += 1
            slot_steps += len(remaining)
            for item_id in list(remaining):
                if remaining[item_id] > 0:
                    remaining[item_id] -= 1
                    useful_steps += 1
            clock += step_seconds

        for item in batch:
            records.append(
                {
                    "id": item.id,
                    "arrived_at": item.arrived_at,
                    "started_at": batch_started,
                    "finished_at": clock,
                    "queue_wait": batch_started - item.arrived_at,
                    "service_time": clock - batch_started,
                    "turnaround": clock - item.arrived_at,
                    "steps": steps,
                }
            )

    return {
        "records": records,
        "slot_steps": slot_steps,
        "useful_steps": useful_steps,
        "steps": slot_steps,
    }

def summarize_queue(result) -> dict:
    # Aggregates for one simulation.
    records = result["records"]
    if not records:
        raise ValueError("no records to summarise")

    waits = sorted(record["queue_wait"] for record in records)
    turnarounds = sorted(record["turnaround"] for record in records)
    services = sorted(record["service_time"] for record in records)
    count = len(records)

    slot_steps = result["slot_steps"]
    efficiency = (
        result["useful_steps"] / slot_steps if slot_steps else 1.0
    )

    return {
        "requests": count,
        "mean_wait": sum(waits) / count,
        "p95_wait": waits[min(count - 1, int(0.95 * count))],
        "max_wait": waits[-1],
        "mean_service": sum(services) / count,
        "mean_turnaround": sum(turnarounds) / count,
        "p95_turnaround": turnarounds[min(count - 1, int(0.95 * count))],
        "batch_efficiency": efficiency,
        "idle_slots": slot_steps - result["useful_steps"],
    }


    

