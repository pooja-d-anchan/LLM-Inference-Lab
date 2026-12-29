# LLM Inference Lab

A hands-on investigation into LLM inference internals, optimization
techniques, performance bottlenecks, and engineering trade-offs.

This project explores how autoregressive decoder-only language models
process requests and how inference optimization techniques influence
latency, throughput, memory efficiency, and output quality.

Rather than focusing only on theoretical explanations, the experiments
compare different configurations, measure their behavior, and validate
correctness wherever applicable.

## Experiments

| No. | Experiment | Focus |
|---|---|---|
| 01 | Prefill and Decode | Input shapes, token generation and KV cache growth |
| 02 | KV Caching | Cached versus uncached autoregressive decoding |
| 03 | Prefix Caching | Shared-prefix reuse and first-token latency |
| 04 | PagedAttention | Block allocation, memory waste and block reclamation |
| 05 | Continuous Batching | Scheduling, throughput and queue latency |
| 06 | Chunked Prefill | TTFT versus inter-token latency trade-offs |
| 07 | Weight Quantization | Model size, inference speed and output quality |
| 08 | Speculative Decoding | Draft-token acceptance, verification and latency |

## Key Findings

| Experiment | Observed Result |
|---|---|
| Prefill and Decode | Input shape changed from [1, 6] to [1, 1], while cached tokens increased from 6 to 7 |
| KV Caching | 9.76x decode speedup for a 256-token prompt |
| Prefix Caching | 5.20x–5.43x first-token speedup, including cache-copy overhead |
| PagedAttention | Reserved token slots reduced from 1,024 to 464 for the same four requests |
| Continuous Batching | 1.50x simulated throughput improvement |
| Chunked Prefill | 64.7% reduction in median maximum ITL, with a 33% increase in incoming-request TTFT |
| Weight Quantization | 51.18% reduction in serialized model size and approximately 66% higher decode throughput |
| Speculative Decoding | Up to 68.75% fewer target-model forward passes, but higher overall latency |

## Experimental Environment

- Target model: GPT-2 (124.4M parameters)
- Draft model: DistilGPT-2 (81.9M parameters)
- Execution device: CPU
- Framework: PyTorch 2.16.0+cpu
- Transformers: 5.23.0
- Operating environment: WSL2 / Ubuntu

Detailed hardware and software information is available in
`environment.txt`.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/pooja-d-anchan/llm-inference-lab.git
cd llm-inference-lab
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the CPU build of PyTorch:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
```

Install the remaining recorded dependencies:

```bash
python -m pip install -r requirements.txt
```

Use a compatible Python version as recorded in `environment.txt`.
If the exact CPU wheel is unavailable for your platform, consult the
official PyTorch installation guide.

Model weights and tokenizers are downloaded from Hugging Face during
the first execution.

## Running the Experiments

```bash
python 01_prefill_decode.py
python 02_kv_cache_benchmark.py
python 03_prefix_cache_benchmark.py
python 04_paged_attention.py
python 05_continuous_batching.py
python 06_chunked_prefill.py
python 07_weight_quantization.py
python 08_speculative_decoding.py
```

## Observations and Trade-offs

- KV caching reduces redundant computation but increases memory usage.
- Prefix caching benefits requests sharing an identical token prefix.
- PagedAttention improves KV cache allocation efficiency.
- Continuous batching improves batch-slot utilization and simulated throughput.
- Chunked prefill can improve latency consistency at the expense of
  higher TTFT for incoming requests.
- Quantization can improve inference performance while introducing
  quality degradation.
- Speculative decoding does not necessarily improve latency, even
  when it reduces target-model forward passes.

## Benchmark Limitations

These experiments were conducted on a local CPU environment.
PagedAttention and continuous batching are simplified simulations,
not production inference-engine implementations.

Chunked prefill uses serial CPU interleaving to demonstrate scheduling
trade-offs.

Quantization quality evaluation is based on a limited sample and
should not be generalized to overall model quality.

Speculative decoding validates greedy output equivalence rather than
probabilistic sampling equivalence.

The reported results are observations from individual experimental
configurations, not universal performance claims. Results may vary
with hardware, model architecture, sequence length, workload,
precision and runtime.

## Related Article

LLM Inference Essentials: Engineering Speed at Scale

The companion article explains the concepts, experimental results,
architectural considerations and optimization trade-offs.

A link will be added upon publication.

## Future Work

- Model memory profiling
- CPU versus GPU inference benchmarking
- Model size and precision comparisons
- Multi-request serving benchmarks
- Inference cost per million tokens
- Provider and deployment comparisons

## Author

Pooja D Anchan

AI/LLM Engineering | Inference Engineering | Technical Writing

- GitHub: https://github.com/pooja-d-anchan
- LinkedIn: https://www.linkedin.com/in/pooja-d-anchan/
- Portfolio: https://pooja-d-anchan.github.io/
