"""Experiment 08: greedy speculative decoding with real model computations.

Both models use independent KV caches. No generate() black box, no sampling,
no EOS-based early stopping: every run emits exactly NEW_TOKENS.
"""
import inspect
import statistics
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET = "openai-community/gpt2"
DRAFT = "distilbert/distilgpt2"
THREADS = 4
NEW_TOKENS = 32
DRAFT_LENGTH = 4
RUNS = 5

PROMPTS = [
    (
        "TECHNICAL",
        "Large language model inference consists of a prefill phase and "
        "a decode phase. The KV cache helps reduce latency by"
    ),
    (
        "STRUCTURED",
        "The days of the week are Monday, Tuesday, Wednesday, Thursday, "
        "Friday, Saturday and Sunday. The days of the week are"
    ),
]


def num_params(model):
    return sum(p.numel() for p in model.parameters())


def cache_keyword(model):
    params = inspect.signature(model.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def cache_length(cache):
    return 0 if cache is None else int(cache.get_seq_length())


def crop_cache(cache, keep):
    """Remove rejected suffix; do not grow a cache that lags the sequence."""
    if cache is None:
        return
    drop = cache_length(cache) - keep
    if drop > 0:
        cache.crop(-drop)
        assert cache_length(cache) == keep


def forward(model, input_ids, cache, keyword, all_logits=False):
    """A real forward pass; the caller supplies only the uncached suffix."""
    kwargs = {
        "input_ids": input_ids,
        "use_cache": True,
        "logits_to_keep": 0 if all_logits else 1,
    }
    if cache is not None:
        kwargs[keyword] = cache
    out = model(**kwargs)
    new_cache = getattr(out, "past_key_values", None)
    if new_cache is None:
        new_cache = getattr(out, "cache", None)
    if new_cache is None:
        raise RuntimeError("Model did not return a KV cache.")
    return out.logits, new_cache


def token_tensor(tokens, like):
    return torch.tensor([tokens], dtype=like.dtype, device=like.device)


def decide(proposed, predictions):
    """Match a contiguous prefix; add the target correction or bonus."""
    assert len(predictions) == len(proposed) + 1
    accepted = 0
    for a, b in zip(proposed, predictions):
        if a != b:
            break
        accepted += 1
    return accepted, proposed[:accepted] + [predictions[accepted]]


@torch.inference_mode()
def baseline(target, ids, target_kw):
    """Ordinary greedy decoding: prefill, then one target call per token."""
    start = time.perf_counter()
    logits, cache = forward(target, ids, None, target_kw)
    first = int(logits[0, -1].argmax().item())
    first_time = time.perf_counter()
    emitted = [first]
    token = token_tensor([first], ids)
    target_calls = 1

    while len(emitted) < NEW_TOKENS:
        logits, cache = forward(target, token, cache, target_kw)
        next_id = int(logits[0, -1].argmax().item())
        emitted.append(next_id)
        token = token_tensor([next_id], ids)
        target_calls += 1

    finish = time.perf_counter()
    ttft = (first_time - start) * 1000
    decode = (finish - first_time) * 1000
    return {
        "generated": emitted,
        "ttft_ms": ttft,
        "decode_ms": decode,
        "total_ms": (finish - start) * 1000,
        "decode_tps": (NEW_TOKENS - 1) * 1000 / decode,
        "target_calls": target_calls,
        "target_decode_calls": target_calls - 1,
        "draft_calls": 0,
    }


@torch.inference_mode()
def speculative(target, draft, ids, target_kw, draft_kw):
    """Greedy speculative verification with real KV-cache rollback.

    Invariant before each round:
      seq contains the prompt and all committed output tokens.
      target_cache contains seq except its last (pending) token.
      draft_cache contains a prefix of seq, possibly lagging behind.
    """
    start = time.perf_counter()
    logits, target_cache = forward(target, ids, None, target_kw)
    first = int(logits[0, -1].argmax().item())
    first_time = time.perf_counter()

    prompt_len = ids.shape[1]
    seq = torch.cat([ids, token_tensor([first], ids)], dim=1)
    draft_cache = None
    target_calls = 1
    draft_calls = 0
    proposed_count = 0
    accepted_count = 0
    all_match_rounds = 0
    mismatch_rounds = 0
    fallback_rounds = 0
    trace = []

    # The first token is emitted before draft work starts. The cost of the
    # draft's first prefill is included in decode_ms and total_ms.
    while seq.shape[1] - prompt_len < NEW_TOKENS:
        remaining = NEW_TOKENS - (seq.shape[1] - prompt_len)
        k = min(DRAFT_LENGTH, remaining - 1)
        old_len = seq.shape[1]
        assert cache_length(target_cache) == old_len - 1

        # Draft k tokens autoregressively. Each call processes only tokens
        # absent from the draft cache (possibly multiple on catch-up).
        proposed = []
        draft_seq = seq
        for _ in range(k):
            offset = cache_length(draft_cache)
            assert offset < draft_seq.shape[1]
            dlogits, draft_cache = forward(
                draft, draft_seq[:, offset:], draft_cache, draft_kw
            )
            draft_calls += 1
            candidate = int(dlogits[0, -1].argmax().item())
            proposed.append(candidate)
            draft_seq = torch.cat(
                [draft_seq, token_tensor([candidate], ids)], dim=1
            )

        # The pending committed token predicts the first proposal.
        # Each subsequent proposal predicts the next token. The final
        # logit row can give a bonus if every proposal was accepted.
        verification = torch.cat(
            [seq[:, -1:], token_tensor(proposed, ids)], dim=1
        )
        tlogits, target_cache = forward(
            target, verification, target_cache, target_kw, all_logits=True
        )
        target_calls += 1
        predictions = tlogits[0].argmax(dim=-1).tolist()
        accepted, committed = decide(proposed, predictions)

        # Commit accepted prefix plus a correction or bonus token.
        seq = torch.cat([seq, token_tensor(committed, ids)], dim=1)
        proposed_count += k
        accepted_count += accepted
        if k == 0:
            fallback_rounds += 1
            outcome = "fallback"
        elif accepted == k:
            all_match_rounds += 1
            outcome = "bonus"
        else:
            mismatch_rounds += 1
            outcome = "correction"

        # Discard rejected KV states. The last committed token remains
        # pending, to be processed by the next verification call.
        keep = seq.shape[1] - 1
        crop_cache(target_cache, keep)
        crop_cache(draft_cache, keep)
        assert cache_length(target_cache) == keep
        assert cache_length(draft_cache) <= keep
        trace.append((k, accepted, len(committed), outcome))

    finish = time.perf_counter()
    emitted = seq[0, prompt_len:].tolist()
    assert len(emitted) == NEW_TOKENS
    assert accepted_count + len(trace) + 1 == NEW_TOKENS
    assert draft_calls == proposed_count
    assert target_calls == len(trace) + 1

    decode = (finish - first_time) * 1000
    return {
        "generated": emitted,
        "ttft_ms": (first_time - start) * 1000,
        "decode_ms": decode,
        "total_ms": (finish - start) * 1000,
        "decode_tps": (NEW_TOKENS - 1) * 1000 / decode,
        "target_calls": target_calls,
        "target_decode_calls": target_calls - 1,
        "draft_calls": draft_calls,
        "proposed": proposed_count,
        "accepted": accepted_count,
        "acceptance_pct": (
            100 * accepted_count / proposed_count if proposed_count else 0
        ),
        "all_match_rounds": all_match_rounds,
        "mismatch_rounds": mismatch_rounds,
        "fallback_rounds": fallback_rounds,
        "trace": trace,
    }


def summarize(runs):
    summary = runs[-1].copy()
    for key in ("ttft_ms", "decode_ms", "total_ms", "decode_tps"):
        summary[key] = statistics.median(r[key] for r in runs)
    return summary


def show(label, r, tokenizer):
    print(f"\n{label}")
    print(f"First-token time: {r['ttft_ms']:.2f} ms")
    print(f"Decode phase time: {r['decode_ms']:.2f} ms")
    print(f"Decode throughput: {r['decode_tps']:.2f} tokens/s")
    print(f"Total measured time: {r['total_ms']:.2f} ms")
    print(f"Target forward passes (including prefill): {r['target_calls']}")
    print(f"Target decode/verification passes: {r['target_decode_calls']}")
    print(f"Draft forward passes: {r['draft_calls']}")
    print(f"Generated continuation: {tokenizer.decode(r['generated'])!r}")


def run_prompt(name, text, tokenizer, target, draft, target_kw, draft_kw):
    ids = tokenizer(text, return_tensors="pt")["input_ids"]
    print("\n" + "=" * 65)
    print(f"PROMPT: {name}")
    print(f"Prompt tokens: {ids.shape[1]}")
    print(f"Input: {text}")
    print("=" * 65, flush=True)

    # Warm up both modes; fresh caches every time.
    baseline(target, ids, target_kw)
    speculative(target, draft, ids, target_kw, draft_kw)

    ordinary_runs, spec_runs = [], []
    for i in range(RUNS):
        # Alternate execution order to reduce order/thermal bias.
        if i % 2 == 0:
            b = baseline(target, ids, target_kw)
            s = speculative(target, draft, ids, target_kw, draft_kw)
        else:
            s = speculative(target, draft, ids, target_kw, draft_kw)
            b = baseline(target, ids, target_kw)
        ordinary_runs.append(b)
        spec_runs.append(s)
        print(
            f"Benchmark run {i + 1}/{RUNS} | "
            f"Identical output: {b['generated'] == s['generated']}",
            flush=True
        )

    b = summarize(ordinary_runs)
    s = summarize(spec_runs)

    show("STANDARD GREEDY DECODING", b, tokenizer)
    show("SPECULATIVE DECODING", s, tokenizer)

    print("\nSPECULATIVE ROUND TRACE (last measured run)")
    print("Round | Proposed | Accepted | Committed | Outcome")
    for i, (p, a, c, outcome) in enumerate(s["trace"], 1):
        print(f"{i:5d} | {p:8d} | {a:8d} | {c:9d} | {outcome}")
    print(f"Draft tokens proposed: {s['proposed']}")
    print(f"Draft tokens accepted: {s['accepted']}")
    print(f"Acceptance rate: {s['acceptance_pct']:.2f}%")
    print(f"All-match rounds: {s['all_match_rounds']}")
    print(f"Mismatch rounds: {s['mismatch_rounds']}")
    print(f"Fallback rounds: {s['fallback_rounds']}")

    same = all(
        a["generated"] == c["generated"]
        for a, c in zip(ordinary_runs, spec_runs)
    )
    repeatable_counts = len({
        (r["target_calls"], r["proposed"], r["accepted"])
        for r in spec_runs
    }) == 1
    print("\nPERFORMANCE AND CORRECTNESS")
    print(f"Target forward-pass reduction: "
          f"{100 * (1 - s['target_calls'] / b['target_calls']):.2f}%")
    print(f"Decode speedup: {b['decode_ms'] / s['decode_ms']:.2f}x")
    print(f"Overall speedup: {b['total_ms'] / s['total_ms']:.2f}x")
    print(f"Repeatable speculative counts: {repeatable_counts}")
    print(f"Identical greedy token IDs across all runs: {same}")
    if not same:
        for i, (a, c) in enumerate(zip(ordinary_runs, spec_runs), 1):
            if a["generated"] != c["generated"]:
                first = next(
                    j for j, (x, y) in enumerate(
                        zip(a["generated"], c["generated"]), 1
                    ) if x != y
                )
                print(f"First mismatch: run {i}, generated position {first}")
                break
        print("WARNING: greedy equivalence did not hold in this run.")
    return same


def main():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)

    # Deterministic greedy decision logic checks independent of the models.
    assert decide([1, 2, 3, 4], [1, 2, 9, 4, 5]) == (2, [1, 2, 9])
    assert decide([1, 2], [1, 2, 3]) == (2, [1, 2, 3])
    assert decide([1, 2], [9, 2, 3]) == (0, [9])
    assert decide([], [5]) == (0, [5])

    tokenizer = AutoTokenizer.from_pretrained(TARGET)
    draft_tokenizer = AutoTokenizer.from_pretrained(DRAFT)
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise RuntimeError("Target and draft token-ID mappings differ.")
    for _, text in PROMPTS:
        assert tokenizer.encode(text) == draft_tokenizer.encode(text)

    target = AutoModelForCausalLM.from_pretrained(
        TARGET, dtype=torch.float32
    ).cpu().eval()
    draft = AutoModelForCausalLM.from_pretrained(
        DRAFT, dtype=torch.float32
    ).cpu().eval()

    assert target.config.vocab_size == draft.config.vocab_size
    target_kw = cache_keyword(target)
    draft_kw = cache_keyword(draft)

    print("\nEXPERIMENT 08 - SPECULATIVE DECODING")
    print(f"Target: {TARGET} ({num_params(target):,} parameters)")
    print(f"Draft: {DRAFT} ({num_params(draft):,} parameters)")
    print(f"PyTorch: {torch.__version__}")
    print(f"Transformers: {transformers.__version__}")
    print(f"Device: CPU | Precision: FP32 | Threads: {THREADS}")
    print(f"Shared token-ID mapping: True")
    print(f"Maximum draft length: {DRAFT_LENGTH}")
    print(f"Generated tokens per prompt: {NEW_TOKENS}")
    print(f"Benchmark runs per mode per prompt: {RUNS}")
    print("Fixed-length greedy generation (EOS does not stop the benchmark).")
    print("Timings exclude loading and tokenization.")
    print("TTFT uses target prefill; draft startup is included in decode time.")
    print("Timing metrics are medians; round counts are from the last run.")

    checks = [
        run_prompt(name, text, tokenizer, target, draft, target_kw, draft_kw)
        for name, text in PROMPTS
    ]
    print("\nFINAL CORRECTNESS CHECK")
    print(f"Identical outputs for both prompts, all runs: {all(checks)}")


if __name__ == "__main__":
    main()
