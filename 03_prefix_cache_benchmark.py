import copy
import time
import statistics
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "openai-community/gpt2"
RUNS = 5

torch.set_num_threads(4)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model = model.to("cpu").eval()

REPORT = """
Infrastructure Performance Report

The inference platform processes incoming requests using a
decoder-only Transformer model. During periods of peak traffic,
the request scheduler manages several concurrent sequences.

Long input prompts increase computational requirements during
the prefill phase. Once generation begins, the model repeatedly
accesses its weights and previously computed key-value states.

GPU memory utilization depends on model size, sequence length,
batch size, activation memory and the precision of stored tensors.
An inefficient allocation strategy can limit the number of
concurrent requests the serving engine can accommodate.

The engineering team monitors time to first token, inter-token
latency, throughput and memory utilization. Optimization techniques
are evaluated against realistic workloads before deployment.

Repeated system instructions and shared documents create
opportunities to reuse previously computed attention states.
However, the effectiveness of cache reuse depends on the
similarity of token prefixes and the availability of cached entries.

The objective is to reduce redundant computation while maintaining
response quality and meeting latency and operational cost targets.
"""

questions = [
    "What causes high prefill latency?",
    "How does GPU memory affect concurrency?",
    "Why is prefix caching useful?"
]

prompts = [
    REPORT + "\nQuestion: " + q + "\nAnswer:"
    for q in questions
]

full_inputs = [
    tokenizer(p, return_tensors="pt").input_ids
    for p in prompts
]

min_length = min(ids.shape[1] for ids in full_inputs)

prefix_len = 0

for i in range(min_length):
    token = full_inputs[0][0, i].item()

    if all(ids[0, i].item() == token for ids in full_inputs):
        prefix_len += 1
    else:
        break

assert 0 < prefix_len < min_length

prefix_ids = full_inputs[0][:, :prefix_len]

print("Model:", MODEL_ID)
print("Precision:", next(model.parameters()).dtype)
print("Shared prefix tokens:", prefix_len)

for i, ids in enumerate(full_inputs):
    print(
        f"Request {i+1}: "
        f"{ids.shape[1]} total tokens, "
        f"{ids.shape[1] - prefix_len} suffix tokens"
    )

# Build the shared prefix cache

with torch.no_grad():

    # Warm-up
    model(
        input_ids=prefix_ids,
        use_cache=True,
        logits_to_keep=1
    )

    start = time.perf_counter()

    shared_cache = model(
        input_ids=prefix_ids,
        use_cache=True,
        logits_to_keep=1
    ).past_key_values

    build_ms = (time.perf_counter() - start) * 1000

print("\nPREFIX CACHE CREATED")
print("Cached tokens:", shared_cache.get_seq_length())
print(f"One-time cache build: {build_ms:.2f} ms")

@torch.no_grad()

def benchmark(full_ids, reuse=False):

    cache = None
    copy_ms = 0.0

    if reuse:

        # Validate that the cached prefix actually matches
        assert torch.equal(
            full_ids[:, :prefix_len],
            prefix_ids
        )

        # Independent cache for each request
        start = time.perf_counter()

        cache = copy.deepcopy(shared_cache)

        copy_ms = (time.perf_counter() - start) * 1000

        # Process only the uncached suffix
        model_input = full_ids[:, prefix_len:]

    else:

        # Process the entire prompt
        model_input = full_ids

    start = time.perf_counter()

    output = model(
        input_ids=model_input,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1
    )

    next_token = output.logits[:, -1, :].argmax(
        dim=-1
    ).item()

    model_ms = (time.perf_counter() - start) * 1000

    return {
        "model_ms": model_ms,
        "copy_ms": copy_ms,
        "total_ms": model_ms + copy_ms,
        "processed_tokens": model_input.shape[1],
        "cache_length": output.past_key_values.get_seq_length(),
        "next_token": next_token
    }

for i, full_ids in enumerate(full_inputs):

    print(f"\n{'=' * 50}")
    print(f"REQUEST {i+1}: {questions[i]}")

    # Warm up both scenarios
    benchmark(full_ids, False)
    benchmark(full_ids, True)

    cold = []
    warm = []

    for run in range(RUNS):

        # Alternate execution order
        if run % 2 == 0:
            cold.append(benchmark(full_ids, False))
            warm.append(benchmark(full_ids, True))
        else:
            warm.append(benchmark(full_ids, True))
            cold.append(benchmark(full_ids, False))

    cold_ms = statistics.median(
        r["model_ms"] for r in cold
    )

    warm_ms = statistics.median(
        r["model_ms"] for r in warm
    )

    copy_ms = statistics.median(
        r["copy_ms"] for r in warm
    )

    warm_total = statistics.median(
        r["total_ms"] for r in warm
    )

    print("\nCACHE MISS")
    print("Tokens processed:", cold[0]["processed_tokens"])
    print(f"First-token time: {cold_ms:.2f} ms")

    print("\nCACHE HIT")
    print("Reused prefix tokens:", prefix_len)
    print("Tokens processed:", warm[0]["processed_tokens"])
    print(f"First-token time: {warm_ms:.2f} ms")
    print(f"Cache copy time: {copy_ms:.2f} ms")
    print(f"Time including copy: {warm_total:.2f} ms")

    print(f"\nModel-only speedup: {cold_ms / warm_ms:.2f}x")
    print(f"Speedup including copy: {cold_ms / warm_total:.2f}x")

    same_tokens = all(
        c["next_token"] == w["next_token"]
        for c, w in zip(cold, warm)
    )

    print("Identical first tokens:", same_tokens)

    print(
        "Original prefix cache unchanged:",
        shared_cache.get_seq_length() == prefix_len
    )
