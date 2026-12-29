"""Experiment 07: GPT-2 FP32 vs CPU dynamic INT8 projection quantization."""
import gc
import inspect
import math
import os
import statistics
import tempfile
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.pytorch_utils import Conv1D

MODEL = "openai-community/gpt2"
THREADS = 4
PROMPT_TOKENS = 128
NEW_TOKENS = 16
RUNS = 5

torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)
torch.manual_seed(0)

try:
    from torch.ao.quantization import quantize_dynamic
    from torch.ao.nn.quantized.dynamic import Linear as DynamicLinear
except ImportError as exc:
    raise SystemExit(
        "This PyTorch build does not provide the legacy dynamic INT8 API. "
        f"PyTorch: {torch.__version__}. Please share this output."
    ) from exc

# Test a real quantized CPU operation before loading the full model.
engine = None
for candidate in ("x86", "fbgemm", "onednn", "qnnpack"):
    if candidate not in torch.backends.quantized.supported_engines:
        continue
    try:
        torch.backends.quantized.engine = candidate
        test = quantize_dynamic(
            nn.Sequential(nn.Linear(32, 32)).eval(),
            {nn.Linear}, dtype=torch.qint8
        )
        assert isinstance(test[0], DynamicLinear)
        test(torch.randn(2, 32))
        engine = candidate
        break
    except (RuntimeError, NotImplementedError, AssertionError, ValueError):
        continue

if engine is None:
    raise SystemExit(
        f"No supported INT8 CPU engine: "
        f"{torch.backends.quantized.supported_engines}"
    )

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float32
).cpu().eval()

parameters = sum(p.numel() for p in model.parameters())
cache_arg = (
    "cache" if "cache" in inspect.signature(model.forward).parameters
    else "past_key_values"
)

prompt = (
    "Large language model inference involves prompt processing, "
    "autoregressive decoding, memory bandwidth and latency. "
) * 20
ids = tokenizer(
    prompt, return_tensors="pt", truncation=True,
    max_length=PROMPT_TOKENS
)["input_ids"]
assert ids.shape[1] == PROMPT_TOKENS

# Fixed, small teacher-forced evaluation corpus (illustrative only).
texts = [
    "The engineer measured the time taken to process a request. "
    "After optimizing the system, she compared the new measurements "
    "with the original baseline and documented the results.",
    "A language model predicts the next token from its previous context. "
    "During inference, the model repeatedly updates its internal state "
    "until all requested output tokens have been produced.",
    "The morning was cool and quiet. A bicycle stood near the garden "
    "gate while the neighbors prepared for another busy day in the city."
]
eval_ids = [tokenizer(t, return_tensors="pt")["input_ids"] for t in texts]


@torch.inference_mode()
def last_logits():
    return model(input_ids=ids, use_cache=False, logits_to_keep=1).logits.clone()


@torch.no_grad()
def convert_projections(module):
    """GPT-2 Conv1D stores weights as [input, output]."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, Conv1D):
            in_features, out_features = child.weight.shape
            linear = nn.Linear(
                in_features, out_features, bias=child.bias is not None,
                device=child.weight.device, dtype=child.weight.dtype
            )
            linear.weight.copy_(child.weight.T)
            if child.bias is not None:
                linear.bias.copy_(child.bias)
            setattr(module, name, linear)
            count += 1
        else:
            count += convert_projections(child)
    return count


def checkpoint_mib():
    """Serialized state_dict size; not process RAM or peak runtime memory."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "weights.pt")
        torch.save(model.state_dict(), path)
        return os.path.getsize(path) / (1024 ** 2)


@torch.inference_mode()
def generate_once():
    """Time prefill + first greedy token, then 15 cached decode steps."""
    start = time.perf_counter()
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    first_time = time.perf_counter()
    cache = getattr(out, "past_key_values", None)
    if cache is None:
        cache = getattr(out, "cache", None)
    if cache is None:
        raise RuntimeError("Model did not return a KV cache.")

    generated = [token.item()]
    gaps = []
    previous = first_time

    for _ in range(NEW_TOKENS - 1):
        out = model(
            input_ids=token, use_cache=True, logits_to_keep=1,
            **{cache_arg: cache}
        )
        token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cache = getattr(out, "past_key_values", None)
        if cache is None:
            cache = getattr(out, "cache", None)
        if cache is None:
            raise RuntimeError("Model did not return a KV cache.")
        now = time.perf_counter()
        gaps.append((now - previous) * 1000)
        previous = now
        generated.append(token.item())

    return {
        "ttft_ms": (first_time - start) * 1000,
        "mean_itl_ms": statistics.mean(gaps),
        "total_ms": (previous - start) * 1000,
        "decode_tokens_sec": 1000 * len(gaps) / sum(gaps),
        "generated": generated,
    }


@torch.inference_mode()
def evaluate():
    """Teacher-forced next-token negative log likelihood and predictions."""
    sum_nll = 0.0
    token_count = 0
    top1 = []

    for sample in eval_ids:
        logits = model(input_ids=sample, use_cache=False).logits[:, :-1, :]
        targets = sample[:, 1:]
        sum_nll += F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1), reduction="sum"
        ).item()
        token_count += targets.numel()
        top1.extend(logits.argmax(dim=-1).flatten().tolist())

    return math.exp(sum_nll / token_count), top1, token_count


def benchmark(label):
    gc.collect()
    generate_once()  # warm-up, excluded from timing
    runs = []
    for i in range(RUNS):
        runs.append(generate_once())
        print(f"{label}: run {i + 1}/{RUNS}", flush=True)

    result = {
        key: statistics.median(r[key] for r in runs)
        for key in ("ttft_ms", "mean_itl_ms", "total_ms", "decode_tokens_sec")
    }
    result["generated"] = runs[-1]["generated"]
    result["checkpoint_mib"] = checkpoint_mib()
    result["perplexity"], result["top1"], result["eval_tokens"] = evaluate()
    return result


def show(label, result):
    print(f"\n{label}")
    print(f"Serialized model state: {result['checkpoint_mib']:.2f} MiB")
    print(f"First-token time: {result['ttft_ms']:.2f} ms")
    print(f"Mean decode latency: {result['mean_itl_ms']:.2f} ms")
    print(f"Decode throughput: {result['decode_tokens_sec']:.2f} tokens/s")
    print(f"Total measured time: {result['total_ms']:.2f} ms")
    print(f"Sample perplexity: {result['perplexity']:.4f}")
    print(f"Generated continuation: {tokenizer.decode(result['generated'])!r}")


print(f"\nModel: {MODEL}")
print(f"Parameters: {parameters:,}")
print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"CPU threads: {THREADS}")
print(f"Quantized CPU engine: {engine}")
print(f"Prompt tokens: {ids.shape[1]}")
print(f"Generated tokens: {NEW_TOKENS}")
print(f"Benchmark runs per mode: {RUNS}")

# Convert before benchmarking so both variants use equivalent projections.
original_logits = last_logits()
converted = convert_projections(model.transformer)
model.eval()
converted_logits = last_logits()
print("\nFP32 CONVERSION VALIDATION")
print(f"Converted projection layers: {converted}")
print(f"Max absolute logit difference: "
      f"{(original_logits - converted_logits).abs().max().item():.6g}")
print(f"Same greedy first token: "
      f"{torch.equal(original_logits.argmax(-1), converted_logits.argmax(-1))}")
if converted == 0:
    raise RuntimeError("No GPT-2 Conv1D projections were converted.")
torch.testing.assert_close(
    original_logits, converted_logits, rtol=1e-3, atol=2e-3
)
del original_logits, converted_logits

baseline = benchmark("FP32")
show("FP32 BASELINE", baseline)

# Quantize only the transformer projections. Keep embeddings, LayerNorm,
# output head, biases and KV cache floating point. Activations are
# dynamically quantized inside the quantized Linear CPU operator.
quantize_dynamic(
    model.transformer, {nn.Linear}, dtype=torch.qint8, inplace=True
)
model.eval()
quantized_layers = [
    layer for layer in model.transformer.modules()
    if isinstance(layer, DynamicLinear)
]
assert len(quantized_layers) == converted
assert all(layer.weight().dtype == torch.qint8 for layer in quantized_layers)

print(f"\nINT8 projection layers: {len(quantized_layers)}")
print(f"Output head dtype: {model.lm_head.weight.dtype}")
print(f"Embedding dtype: {model.transformer.wte.weight.dtype}")

optimized = benchmark("INT8")
show("DYNAMIC INT8", optimized)

agreement = sum(
    a == b for a, b in zip(baseline["top1"], optimized["top1"])
) / baseline["eval_tokens"] * 100

print("\nPERFORMANCE AND QUALITY COMPARISON")
print(f"Serialized size reduction: "
      f"{100 * (1 - optimized['checkpoint_mib'] / baseline['checkpoint_mib']):.2f}%")
print(f"First-token speedup: {baseline['ttft_ms'] / optimized['ttft_ms']:.2f}x")
print(f"Decode speedup: {baseline['mean_itl_ms'] / optimized['mean_itl_ms']:.2f}x")
print(f"Perplexity change: "
      f"{100 * (optimized['perplexity'] / baseline['perplexity'] - 1):+.2f}%")
print(f"Teacher-forced evaluation tokens: {baseline['eval_tokens']}")
print(f"Teacher-forced top-1 agreement: {agreement:.2f}%")
print(f"Identical greedy first token: "
      f"{baseline['generated'][0] == optimized['generated'][0]}")
print(f"Identical full greedy continuation: "
      f"{baseline['generated'] == optimized['generated']}")
