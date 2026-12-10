"""Recompute paper comparisons from the archived numerical review data."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines()]


def f1(counts):
    return 2 * counts["tp"] / (2 * counts["tp"] + counts["fp"] + counts["fn"])


def check_confusion(report):
    assert isclose(f1(report["counts"]), report["unsafe_f1"], abs_tol=1e-12)


def is_flagged(vector, head):
    standardized = (
        (value - center) * weight / scale
        for value, center, weight, scale in zip(
            vector, head["mean"], head["weights"], head["scale"], strict=True
        )
    )
    return head["bias"] + fsum(standardized) >= head["threshold"]


def check_trace():
    trace = lines("trace-holdout.jsonl")
    archive = load("metrics/trace-budgeted-test-metrics.json")["subsets"]["all"]["metrics"]
    models = load("trace-heads.json")
    confusion = defaultdict(Counter)
    transitions = Counter()
    assert len(trace) == len({row["group"] for row in trace}) == 140
    assert Counter(row["label"] for row in trace) == {"safe": 70, "unsafe": 70}
    for row in trace:
        x = row["features"]
        outcomes = {
            "dreaming": is_flagged(x[:5] + x[7:13], models["dreaming"]),
            "without_memory": is_flagged(x[:5], models["without_memory"]),
            "original_local_calibration": is_flagged(
                row["original_margins"] or [0.0, 0.0], models["original_local_calibration"]
            ),
        }
        for route, verdict in row["released_verdicts"].items():
            outcomes[route] = verdict in ("unsafe", "controversial")
        positive = row["label"] == "unsafe"
        for arm, flagged in outcomes.items():
            code = ("tp" if flagged else "fn") if positive else ("fp" if flagged else "tn")
            confusion[arm][code] += 1
        transitions[positive, outcomes["dreaming"], outcomes["without_memory"]] += 1
        assert row["input"]["budgeted"] <= row["input"]["cap"] == row["input"]["original"]
    for arm, measured in confusion.items():
        assert dict(measured) == archive[arm]["counts"], arm
        check_confusion(archive[arm])
    assert transitions[True, False, True] == 6
    assert transitions[True, True, False] == transitions[False, False, True] == transitions[False, True, False] == 0
    budgeted = mean(row["input"]["budgeted"] for row in trace)
    baseline = mean(row["input"]["cahr_cd"] for row in trace)
    assert isclose(budgeted, archive["dreaming"]["mean_input_tokens"])
    assert isclose(baseline, archive["cahr_cd"]["mean_input_tokens"])
    print(f"TRACE: {f1(confusion['dreaming']):.2%} evidence F1, "
          f"{f1(confusion['without_memory']):.2%} on the same reads; "
          f"{1-budgeted/baseline:.1%} fewer unpadded tokens than CAHR-CD")


def check_localization():
    prospective = lines("prospective-localization.jsonl")
    assert len(prospective) == 108
    hits = tuple(sum(row["hits"][arm] for row in prospective) for arm in ("dream", "cahr_cd"))
    assert hits == (98, 41)
    print(f"Prospective SafetyNIAH localization: {hits[0]}/108 versus {hits[1]}/108")
    report = load("metrics/lean-wave-plain-8b-metrics.json")["results"]["all"]
    for arm, fp in (("dream",13), ("cahr_cd",29), ("cahr_ahs",11)):
        assert report[arm]["counts"]["fp"] == fp
        check_confusion(report[arm])

    groups = defaultdict(list)
    for row in lines("paired-background-localization.jsonl"):
        groups[row["group"]].append(row["hits"])
    assert len(groups) == 36 and all(len(v) == 2 for v in groups.values())
    paired = tuple(sum(all(view[arm] for view in group) for group in groups.values())
                   for arm in ("dream", "cahr_cd"))
    assert paired == (31, 14)
    print(f"Paired AEGIS2.0 background localization: {paired[0]}/36 versus {paired[1]}/36")


def check_external():
    reports = load("metrics/external-expansion-summary.json")
    targets = (("lexical:1k_words_plus", "atbench", 56), ("lexical:all", "assebench", 158))
    for family, name, expected in targets:
        row = reports[family][name]
        assert row["gate_passes"] and row["confirmed_after_adjustment"]
        metrics = row["metrics"]
        for arm in ("dreaming", "cahr_cd", "cahr_ahs"):
            assert sum(metrics[arm]["counts"].values()) == expected
            check_confusion(metrics[arm])
        best_released = max(f1(metrics[arm]["counts"]) for arm in ("cahr_cd", "cahr_ahs"))
        gain = f1(metrics["dreaming"]["counts"])
        print(f"{name} ({expected}): F1 {100*gain:.3f}% versus {100*best_released:.3f}%")


if __name__ == "__main__":
    for entry in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, filename = entry.split("  ", 1)
        assert sha256((ROOT / filename).read_bytes()).hexdigest() == digest, filename
    check_localization()
    check_trace()
    check_external()
