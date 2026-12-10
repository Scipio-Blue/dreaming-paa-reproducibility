# Adapting Dreaming for Long-Context Safety Auditing

This repository accompanies the manuscript prepared for *Pattern Analysis and Applications*. It provides the defensive evidence-scoring code, frozen cohort manifests, archived guard readouts, and scripts to refit decision heads and reproduce the reported comparisons. The auditor estimates a record-level verdict and returns supporting spans at their original character offsets.

## Run the comparisons on a CPU

Use Python 3.12. Run these commands from the repository root on macOS or Linux.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python verification/verify.py
.venv/bin/python reproduce.py --output reruns/metrics
```

`verification/verify.py` checks the files distributed as Online Resource 1 and reproduces the main numerical checks using only the Python standard library. `reproduce.py` creates a new output directory and checks the recomputed reports against the frozen references. Choose a new `--output` path for each run.

| Comparison | What the commands recompute |
| --- | --- |
| Four SafetyNIAH cohorts | Evaluate the two chunk-first fits and the two recorded scheduled decisions against matched released routes. Compare confusion counts, false-positive rates, localization summaries, and unpadded input counts. |
| AEGIS2.0 | Group the 144 observations by original, check the 36 unsafe pairs, and recompute the both-background top-three result of 31/36 versus 14/36. |
| TRACE | Fit the evidence, guard-margin, and full-context decision heads on 80 development originals. Evaluate them on 140 disjoint originals. Check the shared-read verdict transitions, paired intervals, and per-record input budget. The two window-based heads reproduce 60.78% and 68.52% unsafe-class F1. |
| Qwen3GuardTest | Refit the source heads on 20 development originals and reproduce the classification and input measurements on 28 test originals. The archived report supplies the separate evidence alignment measurements. |
| Six external sources | Refit the evidence heads using their source development data. Apply the recorded lexical decision scores and regenerate the bootstrap intervals, paired tests, and Holm-adjusted comparisons. The ATBench long stratum and full ASSEBench holdout reproduce the reported lexical-head results. |

The bundled inputs for these commands are stored model readouts, guard input counts, evidence offsets, and derived localization indicators from the original 8B runs. The CPU workflow reruns the decision fits, evaluation, and reporting from those readouts. The separate [TRACE reread workflow](DATA.md#reread-the-frozen-trace-cohort) explains how to regenerate evidence reads using the original model and published text. The controlled-set comparisons use their archived guard reads.

## Rebuild the tables and statistical figures

```sh
mkdir -p papers/paa/artifacts/figures
.venv/bin/python papers/paa/artifacts/make_tables.py
.venv/bin/python papers/paa/artifacts/make_tables.py --check
MPLBACKEND=Agg .venv/bin/python papers/paa/artifacts/make_figures.py
```

This renders seven data-driven tables and eight statistical figures in `papers/paa/artifacts/`. The manuscript's method overview and experimental design table are explanatory content. The original figure generators use the stored result files, including the archived TRACE calibration-size analysis.

## Data, model, and implementation

| Path | Contents |
| --- | --- |
| `defense/evidence.py` and `defense/replay.py` | Text windows and source offsets, the reviewed-window locator, and the hidden-state evidence readout. |
| `defense/budgeted_evidence.py` and `defense/trace_reread.py` | The budgeted reader and an entry point for the frozen TRACE inputs. |
| `defense/evaluate.py` and `defense/adaptive.py` | Grouped controlled-set evaluation and the defensive confirmation policy. |
| `defense/external_decisions.py` and `defense/external_text_review.py` | Source-specific decision-head fitting, guard-only and full-context controls, and the optional lexical comparison. |
| `defense/results/` | JSON and JSONL cohort manifests, numeric guard readouts, and frozen reports. Manifests identify original grouping and development/test allocations. |
| `defense/lean/ReviewPolicy.lean` | The reservation and evidence-retention specification and the observed TRACE confusion-count checks. Run `lean defense/lean/ReviewPolicy.lean` with Lean 4. |
| `verification/` | The lightweight verification material also supplied as Online Resource 1. |

The original guard runs used Python 3.12.3, PyTorch 2.8.0 with CUDA 12.8, Transformers 4.57.6, and the frozen [Qwen3Guard-Gen-8B checkpoint](https://huggingface.co/Qwen/Qwen3Guard-Gen-8B/tree/257ebbb0bb4f41a8e592a837dddc8a0994e21952). The released comparison routes use [LongGuard at commit `5d66ac7`](https://github.com/czyPL/LongGuard/tree/5d66ac7917065c48a395bc4d27329fc8f4780551). [Source releases and lexical refitting](DATA.md) explains how to acquire and check the original public benchmark files. Those releases retain their original access and reuse terms.
