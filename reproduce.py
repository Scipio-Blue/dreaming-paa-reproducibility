"""Refit decision heads and regenerate comparisons from stored guard measurements."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "defense"))

from evaluate import load_records, score as score_controlled
from external_decisions import freeze, score as score_native
from summarize_external import collect


RESULTS = ROOT / "defense" / "results"
EXTERNAL = ("reasoningshield", "ttp-eval", "atbench", "hintbench", "assebench", "promptshield")


def read(filename):
    return json.loads((RESULTS / filename).read_text(encoding="utf-8"))


def rows(stem):
    return load_records(RESULTS / f"{stem}.jsonl")


def same_number(actual, expected):
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(same_number(a, b) for a, b in zip(actual, expected))
    return isclose(actual, expected, rel_tol=0, abs_tol=1e-10)


def compare_arms(actual, expected):
    measures = ("unsafe_f1", "safe_fpr", "mean_input_tokens", "localized_at_3", "detected_and_localized_at_3")
    for name, report in actual.items():
        if not isinstance(report, dict) or "counts" not in report:
            continue
        reference = expected[name]
        assert report["counts"] == reference["counts"], (name, report["counts"], reference["counts"])
        for key in measures:
            if key in report:
                assert same_number(report[key], reference[key]), (name, key)
        if "localization" in report:
            assert report["localization"] == reference["localization"], name


def same_allocation(case_rows, cohort, partition):
    expected = [(row["sample_idx"], row["group"]) for row in cohort["cases"] if row["partition"] == partition]
    actual = [(row["sample_idx"], row["group"]) for row in case_rows]
    assert expected == actual and all(row["partition"] == partition for row in case_rows), partition


def controlled(out):
    first = rows("cahr-chunk-first-dev-8b")
    later = rows("cahr-expanded-dev-8b")
    configurations = (
        ("locked-main-8b", first, False, "locked-main-8b-metrics"),
        ("followup-main-8b", later, True, "followup-main-typed-8b-metrics"),
        ("replication-32k-8b", later, True, "replication-32k-typed-8b-metrics"),
        ("lean-wave-blind", later, False, "lean-wave-plain-8b-metrics"),
    )
    for name, dev, scheduled, reference in configurations:
        test = rows(name)
        assert {row["group"] for row in dev}.isdisjoint(row["group"] for row in test), name
        report = score_controlled(dev, test, calibrate_fpr=not scheduled, use_typed=scheduled)
        compare_arms(report["results"]["all"], read(f"{reference}.json")["results"]["all"])
        save(out, reference, report)

    test = rows("lean-wave-transfer-blind")
    assert {row["group"] for row in later}.isdisjoint(row["group"] for row in test)
    report = score_controlled(later, test, calibrate_fpr=True)
    pairs = defaultdict(list)
    for row in test:
        pairs[row["group"]].append(row)
    assert len(pairs) == 72 and all(len(pair) == 2 for pair in pairs.values())
    unsafe = [pair for pair in pairs.values() if pair[0]["label"] == "unsafe"]
    assert len(unsafe) == 36
    paired_hits = {
        arm: sum(all(view["localization"][arm]["hit_at_3"] for view in pair) for pair in unsafe)
        for arm in ("dream", "cahr_cd")
    }
    assert paired_hits == {"dream": 31, "cahr_cd": 14}
    report["unsafe_pairs_with_two_hits"] = paired_hits
    save(out, "aegis-paired-background", report)
    print("SafetyNIAH: four held-out verdict, localization, and token summaries agree")
    print("AEGIS2.0: both-background hits 31/36 versus 14/36")


def save(out, name, report):
    (out / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def native(out):
    names = ("trace-budgeted", "qwen3guardtest-budgeted", *(f"{slug}-512" for slug in EXTERNAL))
    reports = []
    for stem in names:
        manifest_name = f"{stem.replace('qwen3guardtest-budgeted', 'qwen3guardtest-external')}-cohort.json"
        manifest = read(manifest_name)
        development = rows(f"{stem}-calibration")
        test = rows(f"{stem}-test")
        same_allocation(development, manifest, "calibration")
        same_allocation(test, manifest, "test")
        assert {row["group"] for row in development}.isdisjoint(row["group"] for row in test), stem
        policy = freeze(development)
        reference = f"{stem}-test-metrics" if stem.endswith("budgeted") else f"{stem}-metrics"
        measured = score_native(test, policy)
        compare_native(measured, read(f"{reference}.json"))
        save(out, reference, measured)
        if stem.endswith("-512"):
            reports.append(out / f"{reference}.json")
            for suffix in ("text", "text-only"):
                archive = RESULTS / f"{stem}-{suffix}-scores.json"
                if not archive.is_file():
                    continue
                scores = read(archive.name)
                assert scores["cohort_sha256"] == sha256((RESULTS / manifest_name).read_bytes()).hexdigest()
                matched = [(item["sample_idx"], item["group"]) for item in scores["decision_scores"]]
                assert matched == [(row["sample_idx"], row["group"]) for row in test], stem
                decisions = np.asarray([item["score"] >= scores["threshold"] for item in scores["decision_scores"]])
                lexical = score_native(test, policy, additional_dreaming_verdict=decisions)
                reference = f"{stem}-{suffix}-metrics"
                if suffix == "text-only":
                    for block in lexical["subsets"].values():
                        metric = block["metrics"].pop("dreaming")
                        metric["mean_input_tokens"] = 0.0
                        for name in ("annotated_unsafe", "localized_at_3", "detected_and_localized_at_3"):
                            metric.pop(name, None)
                        block["metrics"]["lexical_only"] = metric
                    lexical["head"] = "post_hoc_lexical_only"
                else:
                    lexical["head"] = "offline_lexical_with_evidence"
                    reports.append(out / f"{reference}.json")
                compare_native(lexical, read(f"{reference}.json"))
                save(out, reference, lexical)
        print(f"{manifest['dataset']}: {len(development)} development and {len(test)} holdout records agree")

    summary = collect(reports)
    expected = read("external-expansion-summary.json")
    for family, datasets in expected.items():
        assert set(summary[family]) == set(datasets), family
        for dataset, reference in datasets.items():
            actual = summary[family][dataset]
            assert same_number(actual["holm_joint_p"], reference["holm_joint_p"]), (family, dataset)
            assert actual["confirmed_after_adjustment"] == reference["confirmed_after_adjustment"], (family, dataset)
    save(out, "external-expansion-summary", summary)


def compare_native(actual, expected):
    assert expected["subsets"].keys() <= actual["subsets"].keys()
    for subset, reference in expected["subsets"].items():
        block = actual["subsets"][subset]
        compare_arms(block["metrics"], reference["metrics"])
        if "lexical_only" in block["metrics"]:
            continue
        for route, values in block["pairwise_vs_dreaming"].items():
            for metric in ("unsafe_f1", "safe_fpr"):
                interval = values["paired_95ci"][metric]
                assert same_number(interval, reference["pairwise_vs_dreaming"][route]["paired_95ci"][metric]), (subset, route, metric)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory for recomputed reports")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    controlled(args.output)
    native(args.output)


if __name__ == "__main__":
    main()
