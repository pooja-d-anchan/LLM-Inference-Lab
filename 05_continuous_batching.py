from collections import deque
import statistics

BATCH_SIZE = 3
STEP_TIME_MS = 20

# Request ID, arrival time (ms), output token count
REQUESTS = [
    ("A", 0, 8),
    ("B", 0, 3),
    ("C", 0, 5),
    ("D", 20, 4),
    ("E", 40, 6),
    ("F", 60, 2),
    ("G", 80, 4),
    ("H", 100, 3)
]


def simulate(continuous=False):

    pending = deque(REQUESTS)
    waiting = deque()
    active = []

    records = {
        name: {
            "arrival": arrival,
            "remaining": tokens,
            "output_tokens": tokens,
            "start": None,
            "first_token": None,
            "finish": None
        }
        for name, arrival, tokens in REQUESTS
    }

    now = 0
    iterations = 0
    generated_tokens = 0

    print("\nSCHEDULING TIMELINE")

    while pending or waiting or active:

        # Move newly arrived requests into the queue
        while pending and pending[0][1] <= now:

            name, _, _ = pending.popleft()
            waiting.append(name)

        # Skip an idle interval if no requests are ready
        if not active and not waiting:

            if pending:
                now = pending[0][1]

            continue

        # Admission policy
        if continuous or not active:

            while waiting and len(active) < BATCH_SIZE:

                name = waiting.popleft()
                active.append(name)

                records[name]["start"] = now

        iterations += 1
        step_end = now + STEP_TIME_MS

        print(
            f"Step {iterations:02d} | "
            f"{now:3d}-{step_end:3d} ms | "
            f"Active: {','.join(active)}"
        )

        finished = []

        # Simulate one generated token per active request
        for name in active:

            record = records[name]

            record["remaining"] -= 1
            generated_tokens += 1

            if record["first_token"] is None:

                record["first_token"] = step_end

            if record["remaining"] == 0:

                record["finish"] = step_end
                finished.append(name)

        # Remove completed requests
        for name in finished:

            active.remove(name)

        now = step_end

    # Validate completion of the entire workload
    assert generated_tokens == sum(
        tokens for _, _, tokens in REQUESTS
    )

    assert all(
        r["remaining"] == 0
        for r in records.values()
    )

    makespan_ms = now

    available_slots = iterations * BATCH_SIZE

    slot_utilization = (
        generated_tokens / available_slots
    ) * 100

    throughput = (
        generated_tokens / (makespan_ms / 1000)
    )

    mean_queue = statistics.mean(
        r["start"] - r["arrival"]
        for r in records.values()
    )

    mean_first_token = statistics.mean(
        r["first_token"] - r["arrival"]
        for r in records.values()
    )

    mean_completion = statistics.mean(
        r["finish"] - r["arrival"]
        for r in records.values()
    )

    print("\nPER-REQUEST METRICS")

    for name, r in records.items():

        print(
            f"Request {name} | "
            f"Queue: {r['start'] - r['arrival']} ms | "
            f"First token: "
            f"{r['first_token'] - r['arrival']} ms | "
            f"Completion: "
            f"{r['finish'] - r['arrival']} ms"
        )

    metrics = {
        "completed_requests": len(records),
        "generated_tokens": generated_tokens,
        "iterations": iterations,
        "makespan_ms": makespan_ms,
        "unused_batch_slots": (
            available_slots - generated_tokens
        ),
        "slot_utilization_pct": slot_utilization,
        "throughput_tokens_sec": throughput,
        "mean_queue_ms": mean_queue,
        "mean_first_token_ms": mean_first_token,
        "mean_completion_ms": mean_completion
    }

    print("\nSUMMARY")

    for key, value in metrics.items():

        print(f"{key}: {value:.2f}")

    return metrics


print("=" * 55)
print("STATIC BATCHING")
print("=" * 55)

static = simulate(continuous=False)


print("\n" + "=" * 55)
print("CONTINUOUS BATCHING")
print("=" * 55)

continuous = simulate(continuous=True)


print("\n" + "=" * 55)
print("PERFORMANCE COMPARISON")
print("=" * 55)

speedup = (
    continuous["throughput_tokens_sec"]
    / static["throughput_tokens_sec"]
)

queue_reduction = (
    1 - continuous["mean_queue_ms"]
    / static["mean_queue_ms"]
) * 100

print(f"Throughput speedup: {speedup:.2f}x")

print(
    f"Average queue time reduction: "
    f"{queue_reduction:.2f}%"
)

print(
    "Identical output token counts:",
    static["generated_tokens"]
    == continuous["generated_tokens"]
)
