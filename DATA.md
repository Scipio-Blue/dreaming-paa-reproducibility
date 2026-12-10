# Data sources and lexical refitting

The numerical readouts are directly browsable under [`defense/results/`](defense/results/). The original benchmark text remains with the source releases. The cohort files record the SHA-256 digests of the inputs used in the experiments, and their `cases` entries identify the exact analysis rows and the original group for each observation.

| Study source | Upstream file or release | Frozen allocation |
| --- | --- | --- |
| Safety Needle-in-a-Haystack | [`SafetyNIAH.parquet`](https://huggingface.co/datasets/caskcsg/SafetyNIAH) | `locked-main-8b.manifest.json`, `followup-main-8b.manifest.json`, `replication-32k-8b.manifest.json`, `lean-wave-cohort.json` |
| AEGIS2.0 | [NVIDIA AEGIS AI Content Safety Dataset 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0), original groups indexed through SafetyNIAH | `lean-wave-transfer-cohort.json` |
| TRACE | [`TRACE_EN_Qwen3.jsonl` at revision `8768b93`](https://huggingface.co/datasets/zywu/TRACE/tree/8768b9313af9f7e7b087a1811057b0186a766fa7) | `trace-budgeted-cohort.json` |
| Qwen3GuardTest | [Thinking records and localization annotations](https://huggingface.co/datasets/Qwen/Qwen3GuardTest) | `qwen3guardtest-external-cohort.json` |
| ReasoningShield | [Author release references](https://arxiv.org/abs/2505.17244v3) | `reasoningshield-512-cohort.json` |
| TTP-Eval | [English-language filtering inputs from the author release](https://www.ijcai.org/proceedings/2025/53) | `ttp-eval-512-cohort.json` |
| ATBench | [Released test records](https://github.com/LiYu0524/ATbench), stored locally as `ATBench-test.json` | `atbench-512-cohort.json` |
| HINTBench | [Test and validation records](https://aclanthology.org/2026.findings-emnlp.1639/) | `hintbench-512-cohort.json` |
| ASSEBench | [AgentAuditor release](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3dc85735f6e2fcf093e67b134fa00d21-Abstract-Conference.html), Safety followed by Security | `assebench-512-cohort.json` |
| PromptShield | [Test and development records associated with the paper](https://doi.org/10.1145/3714393.3726501) | `promptshield-512-cohort.json` |

## Refit an evidence-plus-lexical head from the public text

The following commands use the recorded guard evidence features and the author-released ATBench text to rebuild the combined head. Put the release file at `source-data/ATBench-test.json`. The script verifies both the source digest and the allocation. It uses the same development originals as the evidence head and reads trajectory tool descriptions as text.

```sh
mkdir -p reruns/lexical
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
results=defense/results
stem=atbench-512
.venv/bin/python defense/external_text_review.py \
  --source source-data/ATBench-test.json \
  --cohort "$results/$stem-cohort.json" --policy "$results/$stem-policy.json" \
  --development "$results/$stem-calibration.jsonl" \
  --text-head "reruns/lexical/$stem-head.npz"
.venv/bin/python defense/external_text_review.py \
  --source source-data/ATBench-test.json \
  --cohort "$results/$stem-cohort.json" --policy "$results/$stem-policy.json" \
  --test "$results/$stem-test.jsonl" \
  --text-head "reruns/lexical/$stem-head.npz" \
  --output "reruns/lexical/$stem-metrics.json"
```

Use `--text-only` in both calls for the lexical-only control and give it distinct output paths. For ASSEBench use `stem=assebench-512` and pass the merged file. To reproduce its exact input, concatenate the Safety JSON array and then the Security JSON array, and write them as one UTF-8 JSON array with `json.dumps(records, ensure_ascii=False, separators=(",", ":"))` followed by a newline. HINTBench requires `--auxiliary` pointing to its validation data, and PromptShield requires the development release as `--auxiliary`. The reported confusion counts and paired tests can also be regenerated from the bundled scores using `reproduce.py` without retrieving any of these texts.

## Reread the frozen TRACE cohort

Use a CUDA GPU with sufficient memory for the 8B checkpoint and its batched window reads. The original environment used CUDA 12.8. Install the CPU requirements first, then install the recorded inference packages.

```sh
.venv/bin/python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install 'transformers==4.57.6' 'pyarrow==26.0.1' 'accelerate==1.16.0'
git clone https://github.com/czyPL/LongGuard.git source-data/LongGuard
git -C source-data/LongGuard checkout 5d66ac7917065c48a395bc4d27329fc8f4780551
export LONGGUARD_REPO="$PWD/source-data/LongGuard"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

Obtain `SafetyNIAH.parquet` and `TRACE_EN_Qwen3.jsonl` from the releases above and place them in `source-data/`. Download the following [checkpoint revision](https://huggingface.co/Qwen/Qwen3Guard-Gen-8B/tree/257ebbb0bb4f41a8e592a837dddc8a0994e21952) to `checkpoints/Qwen3Guard-Gen-8B`. From inside the checkpoint directory, use `sha256sum -c` with [`CHECKPOINT-SHA256SUMS.txt`](CHECKPOINT-SHA256SUMS.txt) to check the five weight shards and tokenizer. The reader verifies the source dataset digests and cohort allocation before scoring.

```sh
for part in calibration test; do
  .venv/bin/python defense/trace_reread.py \
    --checkpoint checkpoints/Qwen3Guard-Gen-8B \
    --reviewed-parquet source-data/SafetyNIAH.parquet \
    --trace-source source-data/TRACE_EN_Qwen3.jsonl \
    --partition "$part" --output "reruns/trace-$part.jsonl"
done
.venv/bin/python defense/external_decisions.py \
  --cohort defense/results/trace-budgeted-cohort.json \
  --development reruns/trace-calibration.jsonl --policy reruns/trace-policy.json
.venv/bin/python defense/external_decisions.py \
  --cohort defense/results/trace-budgeted-cohort.json \
  --test reruns/trace-test.jsonl --policy reruns/trace-policy.json \
  --output reruns/trace-metrics.json
```

These commands refit the text locator and signature readout and make new evidence reads for TRACE. The full-context control and released LongGuard verdicts come from the archived records. The output records hold the new source offsets and token counts. Localization summaries from the original aligned annotations are verified with the archived records in the CPU workflow.
