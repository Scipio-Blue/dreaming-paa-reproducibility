"""Summarize paired external benchmark results with Holm adjustments."""

import argparse
import json
from pathlib import Path


BASELINES = ("cahr_cd", "cahr_ahs")


def collect(paths):
    families = {}
    for path in paths:
        report = json.loads(path.read_text())
        head = "lexical" if report.get("head") == "offline_lexical_with_evidence" else "original"
        dataset = path.name.removesuffix("-text-metrics.json").removesuffix("-metrics.json").removesuffix("-512")
        for subset in ("all", "1k_words_plus"):
            if subset not in report["subsets"]:
                continue
            block = report["subsets"][subset]
            methods = {key: {name: record[name] for name in ("n", "unsafe_f1", "safe_fpr", "mean_input_tokens", "counts")}
                       for key, record in block["metrics"].items()}
            sample = methods["dreaming"]["counts"]
            if not (sample["tp"] + sample["fn"] and sample["fp"] + sample["tn"]):
                continue
            relative = {name: block["pairwise_vs_dreaming"][name] for name in BASELINES}
            joint = max(result["one_sided_paired_p"] for result in relative.values())
            record = {"raw_joint_p": joint, "gate_passes": block["gate_passes"], "metrics": methods, "comparisons": relative,
                      "source_report": path.name, "length_range_full": report["length_range"]}
            families.setdefault(f"{head}:{subset}", {})[dataset] = record
    for family in families.values():
        cumulative = 0.0
        order = sorted(family.values(), key=lambda record: record["raw_joint_p"])
        for position, record in enumerate(order):
            cumulative = max(cumulative, min(1.0, (len(order) - position) * record["raw_joint_p"]))
            record["holm_joint_p"] = cumulative
            record["confirmed_after_adjustment"] = record["gate_passes"] and cumulative < 0.05
    return families


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    summary = collect(args.reports)
    with args.output.open("x") as output:
        output.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
