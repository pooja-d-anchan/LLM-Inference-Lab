import time
import statistics
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "openai-community/gpt2"

PREFILL_LEN = 512
CHUNK_SIZE = 128
DECODE_STEPS = 8
RUNS = 5

torch.set_num_threads(4)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model = model.to("cpu").eval()

# Two existing requests
short_prompts = [
    "Efficient inference engineering requires",
    "GPU memory management is important because"
]

short_inputs = [
    tokenizer(p, return_tensors="pt").input_ids
    for p in short_prompts
]

# Incoming long request
text = (
    "Efficient LLM inference requires careful management "
    "of compute resources, memory and scheduling. "
) * 60

long_input = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    max_length=PREFILL_LEN
).input_ids

assert long_input.shape[1] == PREFILL_LEN


@torch.no_grad()
def benchmark(chunked=False):

    streams = []

    # Prepare two ongoing decode requests
    # This setup is outside the timed experiment.
    for ids in short_inputs:

        output = model(
            input_ids=ids,
            use_cache=True,
            logits_to_keep=1
        )

        token = output.logits[:, -1, :].argmax(
            dim=-1, keepdim=True
        )

        streams.append({
            "cache": output.past_key_values,
            "token": token,
            "generated": [token.item()],
            "timestamps": [0.0]
        })

    long_cache = None
    long_token = None
    long_ttft = None
    position = 0
    prefill_calls = 0

    # Treat both initial output tokens as available at t=0.
    start = time.perf_counter()

    def elapsed_ms():

        return (time.perf_counter() - start) * 1000

    # Process a portion of the incoming long prompt
    def prefill_chunk(size):

        nonlocal long_cache, long_token, long_ttft
        nonlocal position, prefill_calls

        end = min(position + size, PREFILL_LEN)

        chunk = long_input[:, position:end]

        output = model(
            input_ids=chunk,
            past_key_values=long_cache,
            use_cache=True,
            logits_to_keep=1
        )

        long_cache = output.past_key_values
        position = end
        prefill_calls += 1

        # Generate the first token only after
        # completing the entire prompt.
        if position == PREFILL_LEN:

            long_token = output.logits[:, -1, :].argmax(
                dim=-1
            ).item()

            long_ttft = elapsed_ms()

    # Decode one token for an existing request
    def decode_one(stream):

        output = model(
            input_ids=stream["token"],
            past_key_values=stream["cache"],
            use_cache=True,
            logits_to_keep=1
        )

        token = output.logits[:, -1, :].argmax(
            dim=-1, keepdim=True
        )

        stream["cache"] = output.past_key_values
        stream["token"] = token
        stream["generated"].append(token.item())
        stream["timestamps"].append(elapsed_ms())

    # Baseline: process the entire long prompt first
    if not chunked:

        prefill_chunk(PREFILL_LEN)

    # Process existing decode requests
    for _ in range(DECODE_STEPS):

        for stream in streams:

            decode_one(stream)

        # Chunked approach: prioritize decode,
        # then process a portion of the long prompt.
        if chunked and position < PREFILL_LEN:

            prefill_chunk(CHUNK_SIZE)

    # Complete any remaining prompt chunks
    while position < PREFILL_LEN:

        prefill_chunk(CHUNK_SIZE)

    total_ms = elapsed_ms()

    # Calculate actual gaps between successive tokens
    itl_values = []

    for stream in streams:

        timestamps = stream["timestamps"]

        for previous, current in zip(
            timestamps, timestamps[1:]
        ):

            itl_values.append(current - previous)

    assert long_cache.get_seq_length() == PREFILL_LEN

    return {
        "long_ttft_ms": long_ttft,
        "mean_itl_ms": statistics.mean(itl_values),
        "max_itl_ms": max(itl_values),
        "total_ms": total_ms,
        "prefill_calls": prefill_calls,
        "long_token": long_token,
        "decode_outputs": [
            s["generated"] for s in streams
        ]
    }


print("Model:", MODEL_ID)
print("Device: CPU")
print("Precision:", next(model.parameters()).dtype)
print("Long prompt tokens:", long_input.shape[1])
print("Chunk size:", CHUNK_SIZE)
print("Ongoing decode requests:", len(short_inputs))

# Warm up both configurations
benchmark(chunked=False)
benchmark(chunked=True)

full_results = []
chunked_results = []

# Alternate execution order
for run in range(RUNS):

    print(f"\nBenchmark run {run + 1}/{RUNS}")

    if run % 2 == 0:

        full_results.append(benchmark(False))
        chunked_results.append(benchmark(True))

    else:

        chunked_results.append(benchmark(True))
        full_results.append(benchmark(False))


def summarize(label, results):

    print(f"\n{label}")

    for key in [
        "long_ttft_ms",
        "mean_itl_ms",
        "max_itl_ms",
        "total_ms"
    ]:

        value = statistics.median(
            result[key] for result in results
        )

        print(f"{key}: {value:.2f}")

    print(
        "Prefill forward passes:",
        results[0]["prefill_calls"]
    )


summarize("FULL PREFILL", full_results)

summarize("CHUNKED PREFILL", chunked_results)

same_long_token = all(
    full["long_token"] == chunked["long_token"]
    for full, chunked in zip(
        full_results, chunked_results
    )
)

same_decode_output = all(
    full["decode_outputs"] == chunked["decode_outputs"]
    for full, chunked in zip(
        full_results, chunked_results
    )
)

print("\nCORRECTNESS VALIDATION")

print(
    "Identical long-prompt first token:",
    same_long_token
)

print(
    "Identical existing decode outputs:",
    same_decode_output
)
