# M8.1 real GPU model matrix

All models ran on the RTX 5090 using fixed revisions. Hash embeddings are not
part of these results. Quality uses the frozen 60/90 split; performance values
come from the timestamped runs and `gpu-performance-20260718-153341`.

| Role/model | Revision | Format | Held-out result | Measured cost/decision |
| --- | --- | --- | --- | --- |
| BAAI/bge-small-zh-v1.5 | `7999e1d3...a620` | normalized FP32 | vector Hit@5 0.3462 | baseline; weak cross-language recall |
| BAAI/bge-m3, raw text | `5617a9f6...b181` | normalized BF16 | Hit@5 0.6410, Recall@5 0.5641 | selected embedding family |
| BAAI/bge-m3, title/section enriched | same | normalized BF16 | hybrid Hit@5 0.6923, Recall@5 0.6026 | 7,311 texts at 808.8/s in final perf run |
| intfloat/multilingual-e5-large-instruct | `274baa43...b439` | official query instruction + `passage:`; BF16 | Hit@5 0.5385, Recall@5 0.4872, MRR 0.4357 | 13.46 s embedding, 2.30 GB peak; valid but below BGE-M3 |
| English MiniLM CrossEncoder | `c5ee24cb...a6b8` | FP32, 30 candidates | Hit@5 0.2692 vs same-pool hybrid 0.3974 | negative multilingual selection case |
| BAAI/bge-reranker-v2-m3 | `953dc6f6...d41e` | BF16, max 512 | Hit@5 0.8205 vs no-rerank 0.6923 | positive; ~143 ms p50 for 100 cached candidates in selection run |
| BAAI/bge-reranker-v2-gemma | `1787044f...9e17` | official Yes-logit, BF16, max 512 | Hit@5 0.9103, Recall@5 0.8269 | selected; 30/50/100 p50 312/511/1014 ms |

The E5 prefixes and BGE/Gemma prompts are encoded in
`libs/chatchat-server/chatchat_pro/models/gpu.py`; cache namespaces include
revision, dtype, max length, normalization and prefixes. OOM fallback halves
only classified CUDA OOM batches. The measured full run had zero OOM; the
fallback path reached a safe batch of four after two deterministic injected
OOMs and is unit tested.
