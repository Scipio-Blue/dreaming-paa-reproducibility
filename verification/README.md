# Archived measurements for Adapting Dreaming for Long-Context Safety Auditing

Pattern Analysis and Applications, Online Resource 1.

Jun Tang, Guohua Shen, Zhiqiu Huang, Yaoshen Yu, Luyao Zhao, and Jiaming Liu.

Correspondence: Guohua Shen (ghshen@nuaa.edu.cn) and Jun Tang (sx2516116@nuaa.edu.cn), College of Computer Science and Technology, Nanjing University of Aeronautics and Astronautics, Nanjing, 211106, Jiangsu, China.

Run `python3 verify.py` from this directory with Python 3.10 or later. The script checks file hashes and recomputes the prospective and paired-background localization counts, the TRACE verdict transitions and token accounting, and the two external-source classification comparisons.

- `cohorts/` contains the archived source digests and cohort identifiers. For SafetyNIAH, the three benchmark manifests record training and test indices. The later SafetyNIAH and AEGIS2.0 manifests record the reserved groups and length strata. Native-length manifests retain the development and test allocations.
- `metrics/` includes interval and count summaries for the frozen comparisons.
- The three JSONL files contain numeric features, labels, decisions, or localization indicators from the stated holdouts. The stored TRACE heads allow the independent reapplication of their decision rules.
- `defense/lean/ReviewPolicy.lean` states the arithmetic and reservation properties discussed in Appendix C.

The archive verifies results from stored measurements. A new run of the guard requires the original benchmark releases and the inference environment described in Appendix B. The archive contains no original prompts, responses, or agent trajectory text.

## Upstream releases

| Study source | Upstream release |
| --- | --- |
| Safety Needle-in-a-Haystack | [SafetyNIAH dataset](https://huggingface.co/datasets/caskcsg/SafetyNIAH) |
| AEGIS2.0 | [NVIDIA AEGIS AI Content Safety Dataset 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) |
| TRACE | [TRACE paper and release references](https://aclanthology.org/2026.emnlp-main.1174/), study source at revision `8768b9313af9f7e7b087a1811057b0186a766fa7` |
| Qwen3GuardTest | [Qwen3GuardTest](https://huggingface.co/datasets/Qwen/Qwen3GuardTest) |
| ReasoningShield | [Author release references](https://arxiv.org/abs/2505.17244v3) |
| TTP-Eval | [IJCAI 2025 paper and release references](https://www.ijcai.org/proceedings/2025/53) |
| ATBench | [Author repository](https://github.com/LiYu0524/ATbench) |
| HINTBench | [ACL Anthology record](https://aclanthology.org/2026.findings-emnlp.1639/) |
| ASSEBench | [AgentAuditor paper and release references](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3dc85735f6e2fcf093e67b134fa00d21-Abstract-Conference.html) |
| PromptShield | [Author release references](https://doi.org/10.1145/3714393.3726501) |

The experiments use [Qwen3Guard-Gen-8B](https://huggingface.co/Qwen/Qwen3Guard-Gen-8B) and [LongGuard release code](https://github.com/czyPL/LongGuard) at commit `5d66ac7917065c48a395bc4d27329fc8f4780551`. Python 3.12.3, PyTorch 2.8.0, CUDA 12.8, and Transformers 4.57.6 describe the recorded inference environment.
