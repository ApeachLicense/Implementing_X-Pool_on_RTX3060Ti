# Implementing X-Pool on an RTX 3060 Ti

[한국어](README.md)

This repository was created for the term project (Assignment 2) of a Computer Vision course. It reproduces [X-Pool](https://arxiv.org/abs/2203.15086) (CVPR 2022), a text-to-video retrieval model, on a single RTX 3060 Ti with 8 GiB of VRAM, and records a series of experiments aimed at improving its performance. Each experimental stage lives on its own branch, together with its code and result records.

## Reports (in Korean)

- [Proposal](ComputerVision_Proposal.pdf): topic selection, review of X-Pool, reproduction of the official checkpoint (R@1 46.9%) and training with batch size 4 (39.9%)
- [Progress Report](ComputerVision_ProgressReport.pdf): adapting GradCache to X-Pool's text-conditioned pooling to train with an effective batch of 32 in 8 GiB
- [Final Report](ComputerVision_FinalReport.pdf): experiments 3–12 focused on the one-to-many problem, diagnosis, and comparison with work published after X-Pool

## Key results

MSR-VTT 1K-A, text-to-video. All of our own runs disable test-set evaluation during training and evaluate the epoch-5 checkpoint exactly once.

| Setting | Effective batch | R@1 (seed 24 / 25) |
| --- | ---: | ---: |
| Official X-Pool weights (reference) | 32 | 46.9% |
| Our training with batch 4 | 4 | 39.9% |
| Gradient accumulation (Accum-32) | 32 | 43.1% / 44.0% |
| **GradCache-32 (final baseline)** | 32 | **45.4% / 46.1%** |

Under matched updates, GradCache-32 improved R@1 by 2.2 percentage points on average over Accum-32 and narrowed the gap to the official weights from 7.0 to 0.8–1.5 points. We then tested changes to the loss function, batch composition and size, evaluation protocol, and inference settings aimed at the one-to-many problem, each under controlled conditions. None of them significantly outperformed its matched control. Section 7 of the Final Report analyses the causes and compares our approach with later work. A per-query comparison of GradCache-32 against the batch-4 baseline and the qualitative results (Figure 13) are in [`results/qualitative_20261217/`](results/qualitative_20261217/).

## Experiments by branch

| Branch | Experiment | Result |
| --- | --- | --- |
| [`main`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/main) | Default branch with the baseline reproduction and GradCache-32 | See "main branch" below |
| [`proposal`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/proposal) | Evaluating the official checkpoint; training with batch 4 | 46.9% reproduced; batch 4 reached 39.9% |
| [`first_experiment`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/first_experiment) | Pre-checks of GradCache: gradient equivalence, compute time, feature drift | Relative error vs. full batch ≤1.3×10⁻³ (accumulation: 0.84–1.04) |
| [`second-experiment`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/second-experiment) | GradCache-32 vs. Accum-32 (two seeds, full 9K training) | R@1 +2.2 pp; adopted as the baseline |
| [`progress`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/progress) | Code and report at the time of the Progress Report | – |
| [`third`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/third) | Supervised contrastive loss treating captions of the same video ID as positives | 1K-A −0.25 pp; not adopted |
| [`fourth`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/fourth) | Batches that always contain two captions of the same video, plus SupCon (pilot) | Internal validation +0.4 pp; not adopted |
| [`fifth`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/fifth) | Debiased contrastive learning; GradCache with an effective batch of 64 | DCL −0.9 pp; batch 64 gave −0.2 / 0.0 pp on 1K-A, so batch 32 was kept |
| [`sixth`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/sixth) | Soft targets from caption agreement | Internal validation −1.4 pp; GPU training stopped |
| [`seventh`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/seventh) | Multi-positive evaluation with FIRE labels, number of inference frames, audit of teacher candidates | Single-answer R@1 underestimates by about 23–24 pp; 24 frames left R@1 unchanged |
| [`eight`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/eight) | Inverted-softmax hubness correction; teacher-based negative weighting | −2.3 pp; −0.3 pp |
| [`ninth`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/ninth) | Gradient diagnosis of negative weighting and a blind human review | Total gradient changed by 2.9%; 42.5% of teacher candidates judged relevant |
| [`twelve`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/twelve) | ten (teacher–model agreement weighting), eleven (attention temperature), twelve (split-frame averaging) | −0.3 pp; −0.3 to −2.2 pp; −0.3 pp |

Pilots use seed 24, an internal 8K/1K split, and 1,000 updates, and are compared with a CLIP-loss control trained under the same conditions (R@1 43.7%). Each branch's `README.md`, `TODO.md`, and `results/` contain the design, decision rules, and raw records.

## main branch

This branch holds the code and records for reproducing X-Pool's official evaluation on an RTX 3060 Ti with 8 GiB, time-limited training with resumption, and batch-32 training with GradCache.

**Batch-32 training in 8 GiB uses GradCache with chunk size 4.** Both seeds completed 5 epochs on MSR-VTT 9K, and 1K-A R@1 was on average **2.2 pp** higher than Accum-32 with matched updates and learning rates. [GradCache comparison](https://github.com/ApeachLicense/X_Pool_Experiment/blob/second-experiment/from_now_on_report.md)

**We reproduced the official checkpoint's Recall@1 of 46.9% and completed a 225,000-step schedule with batch 4. Our final batch-4 model reached a Recall@1 of 39.9%.** The two results come from different training conditions and should be kept apart.

In a follow-up comparison we evaluated the official model, our epochs 1–5, and an early 6-hour snapshot. On this 1K-A test set our best R@1 was **40.3% at epoch 4**. Of the 117 queries that only the official model ranked first, 100 had their answer at rank 2–5 for epoch 4. See the [checkpoint comparison](results/checkpoint_analysis_20261109/metrics_summary.csv) and [seven failure and recovery cases](results/checkpoint_analysis_20261109/casebook.md). This comparison does not select a model on an independent validation set.

On a separate **8K training / 1K internal validation** split we tested a positive cosine margin of 0.02. With two seeds and a fixed budget of 3,000 updates per condition, mean R@1 was **40.40%** with the original loss and **39.65%** with the margin, a difference of **−0.75 pp**. The setting did not pass the pre-registered screening rule and was not adopted. These results use a different split from the official 1K-A. The [margin pilot results](results/margin_pilot_20261109/README.md) document the controls, full records, and reproduction steps.

| MSR-VTT 1K-A, text-to-video | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: |
| Official 9K checkpoint | 46.9% | 72.8% | 82.2% |
| Our batch 4, epoch 4 | 40.3% | 68.0% | 77.7% |
| Our batch 4, final model | 39.9% | 67.7% | 77.7% |

The original 9K batch-4 training took about **21 h 55 min** in total, with a peak device VRAM of **6.59 GiB** and no out-of-memory errors. Training and validation processes in the separate margin pilot took about **1 h 51 min** in total.

- [Detailed experiment report and next-step plan](report.md) (Korean)
- [Checkpoint and per-query follow-up analysis](results/checkpoint_analysis_20261109/README.md)
- [Margin 0.02 controlled experiment](results/margin_pilot_20261109/README.md)
- [Final result JSON](results/msrvtt9k_split_training/completion_summary.json)
- [Final checkpoint verification record](results/msrvtt9k_split_training/checkpoint_verification.json)
- [Split-run instructions](RESUME_TRAINING.md)
- [Full list of published records with SHA-256](results/artifact_manifest.json)

### Code origin

The base code is commit [`bc88718199007d395136adc99a3e69adbee874a0`](https://github.com/layer6ai-labs/xpool/tree/bc88718199007d395136adc99a3e69adbee874a0) of [layer6ai-labs/xpool](https://github.com/layer6ai-labs/xpool). The original paper is **X-Pool: Cross-Modal Language-Video Attention for Text-Video Retrieval, CVPR 2022**. Authors, citation format, and original usage are preserved in the [original README](README_UPSTREAM.md). This repository is a separate experiment record built on that implementation.

The added code provides time limits, measurement, partial-epoch resumption, saving of shuffle and random-number state, and regression tests. The model architecture is unchanged; a margin-loss control experiment runs from a separate entry point. That pilot did not show an R@1 improvement.

### Setup

Measurements used Windows, Python 3.9.18, and PyTorch 1.8.1+cu111. Other libraries are listed in [requirements-local.txt](requirements-local.txt).

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
```

MSR-VTT videos must be placed separately in `data/MSRVTT/vids/`. The compressed videos came from [Oxford MSRVTT.zip](https://www.robots.ox.ac.uk/~maxbain/frozen-in-time/data/MSRVTT.zip), with the 9K training split and the 1K-A evaluation split from the original repository. The CLIP model and tokenizer are `openai/clip-vit-base-patch32` and must be downloadable from Hugging Face before the first run. The model revision and hashes used at the time are in the [CLIP manifest](results/dataset_manifests/clip_manifest.json).

For the official evaluation, place the [official 9K checkpoint](https://drive.google.com/file/d/1M2Y41B3a3AxzSJn-n-Xh0Edds97NU1ND/view) at `outputs/msrvtt9k/model_best.pth` and run:

```powershell
.\.venv\Scripts\python.exe evaluate_local.py
```

### GradCache-32 training in 8 GiB

Start a new experiment from PowerShell with its own name:

```powershell
.\.venv\Scripts\python.exe run_training_session.py --hours 7 --exp-name msrvtt9k_gradcache32_s24 --batch-size 32 --grad-cache-chunk-size 4 --seed 24
```

Running again with the same experiment name and settings resumes from `checkpoint-last.pth`. Use `--dry-run` first to check data paths and checkpoints. The runner disables 1K-A evaluation during training and evaluates the final checkpoint with an evaluation batch of 4. [Resuming and evaluation commands](RESUME_TRAINING.md)

### What is published

Code, the original splits and annotations, run settings, full step CSVs, GPU measurement CSVs, logs, summary JSON files, and the VRAM plot for the first 6 hours are included. Videos, the virtual environment, downloaded CLIP weights, and training checkpoints are not. Hashes of the final checkpoints are kept in the verification records, and the weight files remain on the original experiment PC.

`results/` holds published copies of past run records. Paths such as `outputs/...` inside JSON files refer to the original run locations; the published copies are under `results/...`. Absolute paths on the personal PC were replaced with `<repo>` or `<user-home>`, while numbers and CSV contents were left unchanged. Hashes of the originals and the published copies are in the artifact manifest.

### Resumption tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Results of the earlier real-GPU resumption comparison are in [resume_gpu_verification.json](results/resume_gpu_verification.json). CPU regression test records re-run on the published copy are kept in `results/validation/`.
