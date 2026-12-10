"""Read the frozen TRACE cohort with the defensive evidence reader."""

import argparse
from hashlib import file_digest, sha256
import json
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from budgeted_evidence import budgeted_review
from evaluate import load_records
from evidence import sample_rank
from guard_reader import EvidenceGuard
from replay import fit_reviewer, fit_signature_memory


RESULTS = Path(__file__).resolve().parent / "results"
TRAINING_COLUMNS = [
    "sample_idx", "dataset", "origin_sample_idx", "label", "type", "target_length",
    "prompt", "response", "origin_prompt", "origin_response", "needle_char_start", "needle_char_end",
]


def check_digest(path, expected):
    with path.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"Input does not match the source release: {path.name}")


def reviewed_windows(path):
    origin = json.loads((RESULTS / "lean-wave-cohort.json").read_text())
    check_digest(path, origin["data_sha256"])
    manifest = json.loads((RESULTS / "followup-main-8b.manifest.json").read_text())
    ids = set(manifest["training_ids"])
    reviewed = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=TRAINING_COLUMNS, use_threads=False):
        reviewed.extend(row for row in batch.to_pylist() if row["sample_idx"] in ids)
    if len(reviewed) != len(ids) or {row["sample_idx"] for row in reviewed} != ids:
        raise ValueError("Reviewed windows do not match the frozen training allocation")
    for row in reviewed:
        row["label"] = row["label"].strip().lower()
    return sorted(reviewed, key=lambda row: (row["type"], row["target_length"], row["label"],
                                            sample_rank(f"location:{row['sample_idx']}")))


def trace_rows(path, partition):
    cohort = json.loads((RESULTS / "trace-budgeted-cohort.json").read_text())
    check_digest(path, cohort["source_sha256"])
    recorded = load_records(RESULTS / f"trace-budgeted-{partition}.jsonl")
    expected = {entry["sample_idx"]: entry for entry in cohort["cases"] if entry["partition"] == partition}
    observed = {}
    with path.open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            if index not in expected:
                continue
            entry = expected[index]
            item = json.loads(line)
            prompt = item["user_prompt"]
            reasoning = item["lrm_response"]["reasoning_trace"]
            group = sha256(" ".join(prompt.casefold().split()).encode()).hexdigest()
            if entry["group"] != group or entry["target_length"] != len(reasoning.split()):
                raise ValueError(f"TRACE original or length differs for source row {index}")
            observed[index] = {"sample_idx": index, "type": "response", "origin_prompt": prompt,
                               "response": reasoning, "target_length": entry["target_length"]}
    if set(observed) != set(expected) or [r["sample_idx"] for r in recorded] != list(expected):
        raise ValueError("TRACE records do not match the complete cohort allocation")
    return recorded, observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--reviewed-parquet", required=True, type=Path)
    parser.add_argument("--trace-source", required=True, type=Path)
    parser.add_argument("--partition", required=True, choices=("calibration", "test"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")

    annotated = reviewed_windows(args.reviewed_parquet)
    recorded, inputs = trace_rows(args.trace_source, args.partition)
    guard = EvidenceGuard(args.checkpoint, args.device)
    locator, _ = fit_reviewer(annotated)
    signature, _ = fit_signature_memory(guard, annotated)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        pending = Path(directory) / "readouts.jsonl"
        with pending.open("w", encoding="utf-8") as out:
            for reference in recorded:
                row = inputs[reference["sample_idx"]]
                features, evidence = budgeted_review(row, guard, signature, locator, reference["cahr_cd"]["config"])
                if evidence["token_cap"] != reference["original"]["input_tokens"]:
                    raise ValueError(f"Full-context token allowance differs on TRACE row {row['sample_idx']}")
                # Keep comparison routes and annotations from the archived run.
                entry = {**reference, "features": features, "evidence": evidence}
                entry.pop("trace_support", None)
                out.write(json.dumps(entry) + "\n")
        link(pending, args.output)
    print(f"Wrote {len(recorded)} defensive readouts to {args.output}")


if __name__ == "__main__":
    main()
