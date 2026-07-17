# ChatChat Pro benchmark evidence

The public `qa_v1` dataset contains 120 Chinese questions: 108 answerable items
grounded in 27 synthetic policy chunks and 12 out-of-scope questions. No private
documents or remote model credentials are used.

Reproduce the latest comparison on Windows:

```powershell
.\scripts\run_chatpro_benchmark.ps1
```

Latest committed run: [`20260718-030147`](runs/20260718-030147/).

At `top_k=5`, the measured upstream keyword baseline produced Hit@K 0.9000,
Recall@K 0.9000, MRR 0.9000, citation precision 1.0000 and refusal accuracy
0.9000. ChatChat Pro produced Hit@K 0.9000, Recall@K 0.9583, MRR 0.9583,
citation precision 1.0000 and refusal accuracy 0.9583. These values come from
the committed [`summary.json`](runs/20260718-030147/summary.json), not constants
inside the runner.

The raw per-question output is in
[`raw.jsonl`](runs/20260718-030147/raw.jsonl), and categorized failures are in
[`reports/error_analysis.md`](reports/error_analysis.md).
