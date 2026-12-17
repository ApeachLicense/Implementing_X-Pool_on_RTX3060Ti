# Qualitative results of the final method (Final Report, Section 7.1, Figure 13)

Per-query comparison on MSR-VTT 1K-A between the batch-4 baseline (epoch 5) and GradCache-32 (seed 24 and 25, 12 frames).

| File | Content |
|---|---|
| `gradcache32_full_s24_1ka_f12.npz`, `gradcache32_full_s25_1ka_f12.npz` | 1K-A text-to-video cosine similarity matrices of the final GradCache-32 checkpoints (`checkpoint-epoch5.pth`), saved during the inference frame-count comparison (Section 4.2). R@1 45.4% / 46.1%. |
| `select_cases.py` | Compares per-query ranks with the batch-4 baseline (`results/checkpoint_analysis_20261109/epoch5/queries.csv`) and writes the two files below. |
| `query_comparison.csv` | Rank and top-1 video of every 1K-A query for batch 4 and both GradCache-32 seeds. |
| `summary.json` | Batch 4 missed but GradCache-32 hit in both seeds: 89 queries (74 of them at batch-4 rank 2–5). Batch 4 hit but GradCache-32 missed in both seeds: 39 queries. |
| `make_figure.py`, `figure13_qualitative.png` | Figure 13. Frames are 4 of the 12 uniform evaluation positions (2nd, 5th, 8th, 11th), read from the local MSR-VTT videos; the extracted frames are not included. |

```
python select_cases.py <epoch5/queries.csv> gradcache32_full_s24_1ka_f12.npz gradcache32_full_s25_1ka_f12.npz <output_dir>
```
