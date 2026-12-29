import time
import statistics
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "openai-community/gpt2"
DEVICE = "cpu"
NEW_TOKENS = 16
RUNS = 3

torch.set_num_threads(4)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model = model.to(DEVICE).eval()

print("Model:", MODEL_ID)
print("Device:", DEVICE)
print("Precision:", next(model.parameters()).dtype)
print("CPU threads:", torch.get_num_threads())
print("PyTorch:", torch.__version__)


@torch.inference_mode()
def benchmark(input_ids, use_cache):

    sequence = input_ids.clone()
    cache = None
    step_times = []
    generated = []

    for step in range(NEW_TOKENS):

        # Process the entire sequence if caching is disabled.
        # Otherwise, process only the newest token after prefill.
        if use_cache and step > 0:
            model_input = sequence[:, -1:]
        else:
            model_input = sequence

        start = time.perf_counter()

        output = model(
            input_ids=model_input,
            past_key_values=cache,
            use_cache=use_cache,
            logits_to_keep=1
        )

        next_token = output.logits[:, -1, :].argmax(
            dim=-1, keepdim=True
        )

        elapsed = time.perf_counter() - start
        step_times.append(elapsed * 1000)

        if use_cache:
            cache = output.past_key_values

        generated.append(next_token)
        sequence = torch.cat([sequence, next_token], dim=1)

    return {
        "first_token_ms": step_times[0],
        "mean_decode_ms": statistics.mean(step_times[1:]),
        "total_ms": sum(step_times),
        "generated": torch.cat(generated, dim=1)
    }

text = (
    "Efficient LLM inference requires careful management "
    "of computation, memory and scheduling. "
) * 100

all_ids = tokenizer(
    text,
    return_tensors="pt"
).input_ids

for prompt_length in [32, 256]:

    input_ids = all_ids[:, :prompt_length].to(DEVICE)

    print(f"\nPrompt length: {prompt_length} tokens")

    # Warm up both configurations
    benchmark(input_ids, True)
    benchmark(input_ids, False)

    results = {True: [], False: []}

    # Alternate execution order
    for run in range(RUNS):
        order = [True, False] if run % 2 == 0 else [False, True]

        for enabled in order:
            results[enabled].append(
                benchmark(input_ids, enabled)
            )

    for enabled, measurements in results.items():

        ttft = statistics.median(
            r["first_token_ms"] for r in measurements
        )

        decode = statistics.median(
            r["mean_decode_ms"] for r in measurements
        )

        total = statistics.median(
            r["total_ms"] for r in measurements
        )

        print(f"\nKV CACHE: {'ON' if enabled else 'OFF'}")
        print(f"First-token time: {ttft:.2f} ms")
        print(f"Mean decode latency: {decode:.2f} ms")
        print(f"Total measured time: {total:.2f} ms")

    same_output = torch.equal(
        results[True][0]["generated"],
        results[False][0]["generated"]
    )

    print("\nIdentical generated tokens:", same_output)
