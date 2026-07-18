# Real model integration

## Local CPU profile

The Windows local default uses lazy, CPU-bound adapters so importing or running
the deterministic smoke profile does not require weights:

| Role | Model ID | Measured local result |
| --- | --- | --- |
| Embedding | `BAAI/bge-small-zh-v1.5` | 2 rows x 512 dimensions on CPU |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 2 pair scores on CPU |

The embedding model is multilingual/Chinese-oriented. The default reranker is a
small real CrossEncoder trained on MS MARCO and is chosen for a 16 GB / GTX 1650
local footprint; it is an English-oriented quality baseline, not a claim of
Chinese production optimality. A Chinese BGE reranker can be selected with
`CHATPRO_LOCAL_RERANK_MODEL` or supplied through the remote rerank adapter.
`BAAI/bge-reranker-base` is supported by the same adapter but its roughly 1 GB
weight is intentionally not downloaded by the default initialization.

Models are downloaded only when the adapter is first used and cached under
`CHATPRO_LOCAL_MODEL_CACHE_DIR` (default `data/chatpro/models/`, Git-ignored).
The adapter records the model ID, CPU device, batch size and normalization mode;
it never records credentials or model weights in traces. `force_local_embedding`
is reserved for deterministic smoke tests and uses the existing hash adapter.
It is excluded from real quality benchmark runs.

Install the declared runtime dependencies in the repository Python 3.11 venv:

```powershell
.\.venv\Scripts\python.exe -m pip install "sentence-transformers>=3.0,<4.0"
```

The verified local dependency set uses NumPy `1.24.4`, OpenCV `4.10.0.84`,
SciPy `1.10.1`, scikit-learn `1.4.2`, sentence-transformers `3.4.1` and CPU
torch `2.13.0`. Model download may use a temporary `HTTPS_PROXY`; its value is
never persisted.

## OpenAI-compatible profile

When embedding/rerank base URL, API key and model are configured, the runtime
selects `OpenAICompatibleEmbedding` and `OpenAICompatibleReranker` instead of
local weights. Embeddings use `/embeddings` with ordered `data[index]` rows.
Reranking accepts either a `/rerank` response with `results[index,
relevance_score]` or a simple `scores` array. Both adapters support bounded
batching, timeout/retry classification, and return credential-free errors.

The adapter tests use `httpx.MockTransport`; no real key is present in test data.
The local smoke path explicitly sets `CHATPRO_FORCE_LOCAL_EMBEDDING=true`, so it
remains runnable without a model service while real benchmark summaries must
name a non-hash embedding and non-`none` reranker.

## AutoDL GPU profile

The GPU dependency set is separate in `requirements-chatpro-gpu.txt`. Measured
candidates and full revisions are recorded in
`benchmarks/reports/gpu_model_matrix.md`: BGE-small, BGE-M3, multilingual E5,
English MiniLM, BGE reranker v2 M3 and BGE reranker v2 Gemma. E5 uses its
official query instruction and passage prefix; Gemma uses the official
Yes-token logit path. BF16 was numerically stable on compute capability 12.0.

Model cache keys include revision, device, dtype, max length, normalization and
prefixes. Download/cache paths use fixed snapshots and Hugging Face resumable
`.incomplete` semantics. GPU adapters halve classified OOM batches and clear
CUDA memory; other failures propagate. The final Gemma choice improves Hit@5
over the exact same 100-candidate pool from 0.8205 to 0.9103, while English
MiniLM is retained as a negative selection result.
