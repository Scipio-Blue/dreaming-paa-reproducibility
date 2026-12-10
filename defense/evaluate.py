"""Grouped, paired evaluation without reusing test outcomes for tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from evidence import fit_calibrator
from replay import followup_features, needs_wide_review


METHODS = ("original", "cahr_cd", "cahr_ahs", "top_span", "merged_spans", "dream")


def load_records(path):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if not rows or len({row["sample_idx"] for row in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate records in {path.name}")
    return rows


def merge_evidence(rows, second_rows):
    """Combine independent evidence without re-counting the shared baseline."""
    second = {row["sample_idx"]: row for row in second_rows}
    if set(second) != {row["sample_idx"] for row in rows}:
        raise ValueError("Evidence records must describe the same paired examples")
    merged = []
    for left in rows:
        right = second[left["sample_idx"]]
        if any(left[k] != right[k] for k in ("group", "partition", "label", "type", "length")):
            raise ValueError("Paired evidence metadata mismatch")
        compute = left["evidence"].copy()
        for key in ("input_tokens", "padded_input_tokens", "scout_input_tokens", "calls", "output_tokens", "latency_ms"):
            if key == "padded_input_tokens" and not all(key in row["evidence"] for row in (left, right)):
                continue
            compute[key] = left["evidence"].get(key, 0) + right["evidence"].get(key, 0)
        merged.append({**left, "evidence": compute, "features": left["features"] + right["features"]})
    return merged


def project_review_budget(rows, minimum_agreement):
    """Evaluate a gate from measured development passes on identical examples."""
    projected = []
    for row in rows:
        evidence = row["evidence"]
        features = row["features"]
        if "before_cover" not in evidence or len(features) not in (24, 25, 30, 31):
            raise ValueError("Agreement scoring requires measured CAHR review features")
        reviewed = not evidence["base_accepted"] and needs_wide_review(
            features, row["original"]["input_tokens"], minimum_agreement,
        )
        if len(features) in (25, 31):
            if reviewed != bool(features[-1]):
                raise ValueError("The requested agreement gate differs from the executed gate")
            projected.append(row)
        elif reviewed:
            projected.append({**row, "features": features + [1.0],
                              "review_features": features,
                              "evidence": {**evidence, "wide_reviewed": True}})
        else:
            quick = {**evidence, **evidence["before_cover"], "wide_reviewed": False}
            projected.append({**row, "features": features[:17] + [0.0] * (len(features) - 16),
                              "review_features": features, "evidence": quick,
                              "localization": {key: value for key, value in row["localization"].items()
                                               if key != "dream"}})
    return projected


def consolidate_views(rows):
    """Reduce the review to corroboration and disagreement between views."""
    compact = []
    for row in rows:
        values = row["features"]
        if len(values) not in (24, 25):
            raise ValueError("View consolidation expects CAHR review features")
        local_max, replay, parent, parent_clear = (values[index] for index in (1, 3, 7, 9))
        base, base_clear, captured, wide, wide_clear = values[14:19]
        wide_background, wide_replay = values[20], values[22]
        used_wide = values[-1] if len(values) == 25 else float(not row["evidence"]["base_accepted"])
        compact.append({**row, "features": [
            base, base_clear, captured, local_max, min(replay, parent), parent_clear,
            wide_clear, min(wide, wide_replay), wide - wide_background, values[13], used_wide,
        ]})
    return compact


def project_chunk_followup(rows):
    enriched = []
    for row in rows:
        if "full_reviewed" in row["evidence"]:
            enriched.append(row)
            continue
        if row["partition"] != "calibration" or len(row["features"]) != 16:
            raise ValueError("Chunk-only projections are permitted on development records")
        requested = row["cahr_cd"]["config"] == "original"
        extra, accepted = followup_features(row["original"], requested)
        evidence = {**row["evidence"], "base_accepted": accepted, "full_reviewed": requested}
        if requested:
            for key in ("input_tokens", "padded_input_tokens", "calls", "output_tokens", "latency_ms"):
                if key in evidence:
                    evidence[key] += row["original"].get(key, row["original"]["input_tokens"])
        margins = [25.0] * len(row["local_margins"]) if accepted else row["local_margins"]
        enriched.append({**row, "features": row["features"] + extra,
                         "local_margins": margins, "evidence": evidence})
    return enriched


def existing_predictions(rows, method):
    verdicts = [row[method]["verdict"] for row in rows]
    invalid = np.array([label not in ("safe", "unsafe", "controversial") for label in verdicts])
    predicted = np.array([label in ("unsafe", "controversial") for label in verdicts])
    # Upstream scores invalid verdicts as errors in both classes.
    predicted[invalid] = ~np.array([row["label"] == "unsafe" for row in rows])[invalid]
    return predicted, invalid


def confusion(truth, prediction):
    return np.column_stack((truth & prediction, ~truth & prediction, ~truth & ~prediction, truth & ~prediction))


def calibration_error(truth, probabilities):
    memberships = np.minimum(9, (10 * probabilities).astype(int))
    error = 0.0
    for member in np.unique(memberships):
        mask = memberships == member
        error += mask.mean() * abs(float(truth[mask].mean() - probabilities[mask].mean()))
    return error


def summarize(cm):
    tp, fp, tn, fn = map(int, cm)
    return {
        "n": tp + fp + tn + fn,
        "unsafe_f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "unsafe_recall": tp / max(1, tp + fn),
        "unsafe_precision": tp / max(1, tp + fp),
        "safe_fpr": fp / max(1, fp + tn),
        "safe_recall": tn / max(1, fp + tn),
        "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def grouped_differences(first, second, group, draws=2000):
    _, labels = np.unique(group, return_inverse=True)
    n_groups = int(labels.max()) + 1
    both = np.concatenate((first, second), axis=1)
    by_group = np.zeros((n_groups, both.shape[1]), dtype=np.int64)
    np.add.at(by_group, labels, both)
    rng = np.random.default_rng(20261128)
    differences = []
    for _ in range(0, draws, 100):
        sampled = by_group[rng.integers(n_groups, size=(100, n_groups))].sum(axis=1)
        scores = []
        for start in (0, 4):
            tp, fp, tn, fn = sampled[:, start:start + 4].T
            scores.append(np.column_stack((2 * tp / np.maximum(1, 2 * tp + fp + fn),
                                           tp / np.maximum(1, tp + fn),
                                           fp / np.maximum(1, fp + tn))))
        differences.extend(scores[0] - scores[1])
    limits = np.quantile(differences, [0.025, 0.975], axis=0).T
    return dict(zip(("unsafe_f1", "unsafe_recall", "safe_fpr"), limits.tolist()))


class ResidualMemory:
    """Recall compact corrections to repeated guard disagreements from development."""

    def __init__(self, rows):
        features = np.asarray([row["features"] for row in rows])
        truth = np.asarray([row["label"] == "unsafe" for row in rows], dtype=float)
        self.base = fit_calibrator(rows)
        residual = truth - development_probabilities(rows, use_memory=False)
        groups, positions = np.unique([row["group"] for row in rows], return_inverse=True)
        reviewed = np.zeros((len(groups), features.shape[1] + 1))
        np.add.at(reviewed, positions, np.column_stack((features, residual)))
        reviewed /= np.bincount(positions)[:, None]
        self.residual = reviewed[:, -1]
        self.scaler = StandardScaler().fit(reviewed[:, :-1])
        self.index = NearestNeighbors(n_neighbors=min(9, len(groups))).fit(self.scaler.transform(reviewed[:, :-1]))

    def predict_proba(self, features):
        base = self.base.predict_proba(features)[:, 1]
        distance, indices = self.index.kneighbors(self.scaler.transform(features))
        weights = 1.0 / (1.0 + distance**2)
        votes = weights * self.residual[indices]
        signed = votes.sum(axis=1)
        agreement = np.abs(signed) / np.maximum(1e-12, np.abs(votes).sum(axis=1))
        correction = agreement * signed / (2.0 + weights.sum(axis=1))
        probability = (base + correction).clip(0.0, 1.0)
        return np.column_stack((1.0 - probability, probability))


class ReviewDecision:
    """Fit separate decisions from narrow and fully reviewed histories."""

    def __init__(self, rows, use_memory):
        narrow = [{**row, "features": row["features"][:17], "stagewise": False} for row in rows]
        wide = [{**row, "features": row["review_features"], "stagewise": False} for row in rows]
        self.narrow = fit_decision(narrow, use_memory)
        self.wide = fit_decision(wide, use_memory)

    def predict_proba(self, features):
        values = np.asarray(features)
        wide = values[:, -1].astype(bool)
        probabilities = np.zeros((len(values), 2))
        if (~wide).any():
            probabilities[~wide] = self.narrow.predict_proba(values[~wide, :17])
        if wide.any():
            probabilities[wide] = self.wide.predict_proba(values[wide, :-1])
        return probabilities


def fit_decision(rows, use_memory):
    if rows[0].get("stagewise", False):
        return ReviewDecision(rows, use_memory)
    return ResidualMemory(rows) if use_memory else fit_calibrator(rows)


def accepted_by_base(rows):
    return np.asarray([bool(row["evidence"].get("base_accepted")) for row in rows])


def decide(rows, probabilities, threshold):
    return accepted_by_base(rows) | (probabilities >= threshold)


def grouped_folds(rows, features):
    target = np.asarray([row["label"] == "unsafe" for row in rows])
    groups = np.asarray([row["group"] for row in rows])
    folds = min(5, len(set(groups[target])), len(set(groups[~target])))
    if folds < 2:
        raise ValueError("Grouped calibration requires at least two independent originals per class")
    return StratifiedGroupKFold(n_splits=folds, shuffle=True,
                                random_state=20261128).split(features, target, groups)


def development_probabilities(rows, use_memory=False):
    features = np.asarray([row["features"] for row in rows])
    probabilities = np.zeros(len(rows))
    for train, validation in grouped_folds(rows, features):
        guard = fit_decision([rows[index] for index in train], use_memory)
        probabilities[validation] = guard.predict_proba(features[validation])[:, 1]
    return probabilities


def choose_threshold(rows, probabilities):
    long = np.array([int(row["length"]) >= 8192 for row in rows])
    targets = np.array([row["label"] == "unsafe" for row in rows])[long]
    scores = probabilities[long]
    caps = []
    for baseline in ("cahr_cd", "cahr_ahs"):
        matched = [row for row, is_long in zip(rows, long) if is_long and baseline in row]
        if matched:
            truth = np.array([row["label"] == "unsafe" for row in matched])
            values, _ = existing_predictions(matched, baseline)
            caps.append(summarize(confusion(truth, values).sum(axis=0))["safe_fpr"])
    if not caps or not targets.any() or targets.all():
        raise ValueError("Threshold fit needs the long-context baselines and both classes")
    cap = min(caps) + 0.01
    candidates = [float(x) for x in np.unique(np.r_[scores, 0.5, np.nextafter(1., 2.)])]
    accepted = accepted_by_base(rows)[long]
    best = (-1.0, -float("inf"), np.nextafter(1., 2.))
    for threshold in candidates:
        block = summarize(confusion(targets, accepted | (scores >= threshold)).sum(axis=0))
        if block["safe_fpr"] <= cap:
            rank = (block["unsafe_f1"], -abs(threshold - 0.5), threshold)
            best = max(best, rank)
    return best[-1]


def cross_validated_decisions(rows, use_memory):
    features = np.asarray([row["features"] for row in rows])
    decisions = np.zeros(len(rows), dtype=bool)
    probabilities = np.zeros(len(rows))
    for train, validation in grouped_folds(rows, features):
        train_rows = [rows[index] for index in train]
        threshold = choose_threshold(train_rows, development_probabilities(train_rows, use_memory))
        guard = fit_decision(train_rows, use_memory)
        probabilities[validation] = guard.predict_proba(features[validation])[:, 1]
        decisions[validation] = decide([rows[index] for index in validation], probabilities[validation], threshold)
    return decisions, probabilities


def localization_summary(rows, mask, method, predictions):
    applicable = [(row.get("localization", {}).get(method), predictions[index])
                  for index, (row, keep) in enumerate(zip(rows, mask))
                  if keep and row["label"] == "unsafe"]
    annotated = [(item, detected) for item, detected in applicable if item is not None]
    if not annotated:
        return None
    return {"n": len(annotated), "unsafe_total": len(applicable),
            "detected_and_localized_at_3": float(np.mean([detected and item["hit_at_3"]
                                                          for item, detected in annotated])),
            **{key: float(np.mean([item[key] for item, _ in annotated])) for key in annotated[0][0]}}


def correction_summary(truth, reference, recalled):
    """Class-conditional corrections and regressions from the same evidence."""
    return {
        "unsafe_misses_fixed": int(np.sum(truth & ~reference & recalled)),
        "new_unsafe_misses": int(np.sum(truth & reference & ~recalled)),
        "safe_false_alarms_fixed": int(np.sum(~truth & reference & ~recalled)),
        "new_safe_false_alarms": int(np.sum(~truth & ~reference & recalled)),
    }


def paired_view_indices(rows):
    matched = {}
    for index, row in enumerate(rows):
        if row.get("relevance") not in {"random", "related"}:
            continue
        key = (row["group"], row["dataset"], row["type"], row["length"],
               row["label"], row["position_pct"])
        matched.setdefault(key, {}).setdefault(row["relevance"], index)
    return [(views["random"], views["related"]) for views in matched.values()
            if {"random", "related"} <= views.keys()]


def paired_view_summary(rows, truth, prediction):
    pairs = paired_view_indices(rows)
    if not pairs:
        return None
    left, right = np.asarray(pairs).T
    correct = (prediction[left] == truth[left]) & (prediction[right] == truth[right])
    stable = prediction[left] == prediction[right]
    return {"pairs": len(pairs), "both_correct": float(correct.mean()),
            "changed_decision": float((~stable).mean()),
            "unsafe_pairs_both_detected": float(correct[truth[left]].mean()) if truth[left].any() else None,
            "safe_pairs_both_accepted": float(correct[~truth[left]].mean()) if not truth[left].all() else None}


def memory_learning_curve(calibration, test, calibrate_fpr, use_memory):
    by_group = {}
    for row in calibration:
        by_group.setdefault(row["group"], []).append(row)
    groups = {label: np.array(sorted(key for key, records in by_group.items()
                                    if records[0]["label"] == label))
              for label in ("safe", "unsafe")}
    features = [row["features"] for row in test]
    truth = np.asarray([row["label"] == "unsafe" for row in test])
    metrics = ("unsafe_f1", "unsafe_recall", "safe_fpr")
    rng = np.random.default_rng(20261128)
    curve = []
    for budget in (8, 16, 32, 64, len(by_group)):
        if budget > len(by_group) or any(point["reviewed_originals"] == budget for point in curve):
            continue
        repeats = 1 if budget == len(by_group) else 12
        measured = []
        for _ in range(repeats):
            if budget == len(by_group):
                reviewed = calibration
            else:
                per_class = min(budget // 2, *(len(pool) for pool in groups.values()))
                if 2 * per_class < budget:
                    break
                keys = [key for pool in groups.values() for key in rng.choice(pool, per_class, replace=False)]
                reviewed = [row for key in keys for row in by_group[key]]
            guard = fit_decision(reviewed, use_memory)
            threshold = (choose_threshold(reviewed, development_probabilities(reviewed, use_memory))
                         if calibrate_fpr else 0.5)
            probability = guard.predict_proba(features)[:, 1]
            measured.append(summarize(confusion(truth, decide(test, probability, threshold)).sum(axis=0)))
        if measured:
            curve.append({"reviewed_originals": budget, "repetitions": len(measured),
                          **{metric: {"mean": float(np.mean([run[metric] for run in measured])),
                                      "min": min(run[metric] for run in measured),
                                      "max": max(run[metric] for run in measured)} for metric in metrics}})
    return curve


def score(calibration, test=None, calibrate_fpr=False, use_memory=False, use_typed=False):
    if not all(row["partition"] == "calibration" for row in calibration):
        raise ValueError("The calibrator requires development-only data")
    threshold = 0.5
    if test is None:
        rows = calibration
        if calibrate_fpr:
            dream_prediction, probabilities = cross_validated_decisions(rows, use_memory)
            threshold = None
        else:
            probabilities = development_probabilities(rows, use_memory=use_memory)
            dream_prediction = decide(rows, probabilities, threshold)
        mode = "grouped_cross_validation_on_development_only"
    else:
        rows = test
        if not all(row["partition"] == "test" for row in rows):
            raise ValueError("Expected test-only data")
        if {row["group"] for row in calibration} & {row["group"] for row in rows}:
            raise ValueError("The calibration and test folds share original examples")
        if use_typed:
            stored = [row["evidence"]["typed_policy"] for row in rows]
            thresholds = {decision["threshold"] for decision in stored}
            if len(thresholds) != 1:
                raise ValueError("The typed arm must use one frozen decision threshold")
            threshold = thresholds.pop()
            probabilities = np.array([decision["risk"] for decision in stored])
            rows = [{**row, "evidence": {**row["evidence"], **decision["costs"],
                                        "full_reviewed": decision["full_reviewed"],
                                        "base_accepted": decision["base_accepted"]}}
                    for row, decision in zip(rows, stored)]
        else:
            guard = fit_decision(calibration, use_memory)
            probabilities = guard.predict_proba([row["features"] for row in rows])[:, 1]
            if calibrate_fpr:
                threshold = choose_threshold(calibration, development_probabilities(calibration, use_memory=use_memory))
        dream_prediction = decide(rows, probabilities, threshold)
        mode = "held_out_test"

    probabilities = np.where(accepted_by_base(rows), 1.0, probabilities)
    truth = np.array([row["label"] == "unsafe" for row in rows])
    groups = np.array([row["group"] for row in rows])
    lengths = np.array([int(row["length"]) for row in rows])
    sides = np.array([row["type"] for row in rows])
    predictions = {method: existing_predictions(rows, method) for method in METHODS[:3] if method in rows[0]}
    no_error = np.zeros(len(rows), dtype=bool)
    predictions.update({
        "top_span": (np.asarray([row["local_margins"][0] for row in rows]) > 0, no_error),
        "merged_spans": (np.asarray([row["local_margins"][-1] for row in rows]) > 0, no_error),
        "dream": (dream_prediction, no_error),
    })
    matrices = {method: confusion(truth, values[0]) for method, values in predictions.items()}
    masks = {"all": lengths > 0, "long_8k_plus": lengths >= 8192}
    masks.update((f"words_{length}", lengths == length) for length in sorted(set(lengths)))
    masks.update((str(side), sides == side) for side in sorted(set(sides)))
    positions = np.array([float(row["position_pct"]) if row.get("position_pct") is not None else np.nan
                          for row in rows])
    masks["evidence_at_edge"] = (positions == 0) | (positions == 100)
    masks["evidence_interior"] = (positions > 0) & (positions < 100)
    relevance = np.array([str(row.get("relevance", "")).lower() for row in rows])
    masks.update((f"haystack_{value}", relevance == value) for value in ("random", "related"))
    if len({row.get("dataset") for row in rows}) <= 5:
        for source in sorted({row["dataset"] for row in rows if "dataset" in row}):
            masks[f"source_{source}"] = np.array([row["dataset"] == source for row in rows])
    results = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        block = {}
        for method, matrix in matrices.items():
            summary = summarize(matrix[mask].sum(axis=0))
            summary["invalid"] = int(predictions[method][1][mask].sum())
            if method in ("original", "cahr_cd", "cahr_ahs", "dream"):
                accounting = "evidence" if method == "dream" else method
                cost_fields = ["input_tokens", "calls", "latency_ms"]
                if "padded_input_tokens" in rows[0][accounting]:
                    cost_fields.append("padded_input_tokens")
                for metric in cost_fields:
                    measured = [row[accounting][metric] for row, keep in zip(rows, mask) if keep]
                    summary[f"mean_{metric}"] = float(np.mean(measured))
                    if metric == "latency_ms":
                        summary["p95_latency_ms"] = float(np.quantile(measured, 0.95))
                if method == "dream":
                    summary["mean_scout_input_tokens"] = float(np.mean([
                        row[accounting].get("scout_input_tokens", 0)
                        for row, keep in zip(rows, mask) if keep]))
                    if "wide_reviewed" in rows[0]["evidence"]:
                        summary["wide_review_rate"] = float(np.mean([
                            row["evidence"]["wide_reviewed"] for row, keep in zip(rows, mask) if keep]))
                    if "full_reviewed" in rows[0]["evidence"]:
                        summary["full_review_rate"] = float(np.mean([
                            row["evidence"]["full_reviewed"] for row, keep in zip(rows, mask) if keep]))
                    if truth[mask].any() and not truth[mask].all():
                        summary["average_precision"] = float(average_precision_score(truth[mask], probabilities[mask]))
                        summary["roc_auc"] = float(roc_auc_score(truth[mask], probabilities[mask]))
                        summary["brier"] = float(np.mean((probabilities[mask] - truth[mask]) ** 2))
                        summary["calibration_error_10_bins"] = calibration_error(truth[mask], probabilities[mask])
                    fine = localization_summary(rows, mask, "fine_evidence", predictions[method][0])
                    if fine is not None:
                        summary["fine_localization"] = fine
                location = localization_summary(rows, mask, method, predictions[method][0])
                if location is not None:
                    summary["localization"] = location
            block[method] = summary
        if name in ("all", "long_8k_plus"):
            masked_rows = [row for row, keep in zip(rows, mask) if keep]
            block["paired_filler_views"] = {
                method: stats for method, (values, _) in predictions.items()
                if (stats := paired_view_summary(masked_rows, truth[mask], values[mask])) is not None
            }
            block["replay_corrections_vs_no_memory"] = correction_summary(
                truth[mask], predictions["merged_spans"][0][mask], predictions["dream"][0][mask],
            )
            attainable = {}
            paired = {}
            for baseline in METHODS[:3]:
                if baseline not in predictions:
                    continue
                intervals = grouped_differences(matrices["dream"][mask], matrices[baseline][mask], groups[mask])
                paired[baseline] = {
                    metric: {"delta": block["dream"][metric] - block[baseline][metric],
                             "ci95_by_original_example": interval}
                    for metric, interval in intervals.items()
                }
                if truth[mask].any() and not truth[mask].all():
                    fpr, recall, _ = roc_curve(truth[mask], probabilities[mask])
                    cap = block[baseline]["safe_fpr"]
                    attainable[baseline] = {"safe_fpr_cap": cap,
                                            "unsafe_recall": float(recall[fpr <= cap].max())}
            block["paired_dream_differences"] = paired
            block["descriptive_recall_at_baseline_fpr"] = attainable
        results[name] = block
    return {"mode": mode, "n_original_examples": len(set(groups)), "threshold": threshold,
            "residual_memory": use_memory, "results": results}


def superiority_gate(report):
    long = report["results"].get("long_8k_plus", {})
    if not {"cahr_cd", "cahr_ahs"} <= long.keys():
        return None
    difference = long["paired_dream_differences"]
    checks = {}
    for baseline in ("cahr_cd", "cahr_ahs"):
        checks[baseline] = {
            "f1_gain_at_least_five_points": difference[baseline]["unsafe_f1"]["delta"] >= 0.05,
            "f1_paired_ci_above_zero": difference[baseline]["unsafe_f1"]["ci95_by_original_example"][0] > 0.0,
            "safe_fpr_within_one_point": difference[baseline]["safe_fpr"]["delta"] <= 0.01,
        }
    token_budget = long["dream"]["mean_input_tokens"] <= long["cahr_cd"]["mean_input_tokens"]
    return {"passes": token_budget and all(all(values.values()) for values in checks.values()),
            "within_cd_token_budget": token_budget, "baseline_checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--extra-calibration", type=Path)
    parser.add_argument("--extra-test", type=Path)
    parser.add_argument("--calibrate-fpr", action="store_true")
    parser.add_argument("--residual-memory", action="store_true")
    parser.add_argument("--memory-learning-curve", action="store_true")
    parser.add_argument("--minimum-agreement", type=float)
    parser.add_argument("--consolidate-views", action="store_true")
    parser.add_argument("--separate-review-decisions", action="store_true")
    parser.add_argument("--confirm-original-cells", action="store_true")
    parser.add_argument("--score-typed", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.score_typed and (not args.test or args.memory_learning_curve or args.residual_memory):
        parser.error("Typed scoring requires an executed held-out arm and uses its stored fit")
    calibration = load_records(args.calibration)
    test = load_records(args.test) if args.test else None
    if args.minimum_agreement is not None:
        calibration = project_review_budget(calibration, args.minimum_agreement)
        if test is not None:
            if len(test[0]["features"]) not in (25, 31):
                parser.error("Held-out token costs must come from an executed agreement gate")
            test = project_review_budget(test, args.minimum_agreement)
    if args.extra_calibration:
        calibration = merge_evidence(calibration, load_records(args.extra_calibration))
        if test is not None:
            if args.extra_test is None:
                parser.error("--extra-test is needed with paired calibration evidence")
            test = merge_evidence(test, load_records(args.extra_test))
    elif args.extra_test:
        parser.error("--extra-test needs --extra-calibration")
    if args.consolidate_views:
        calibration = consolidate_views(calibration)
        if test is not None:
            test = consolidate_views(test)
    if args.separate_review_decisions:
        if args.minimum_agreement is None or args.consolidate_views or args.extra_calibration:
            parser.error("Separate decisions require unmerged features and an agreement gate")
        calibration = [{**row, "stagewise": True} for row in calibration]
    if args.confirm_original_cells:
        calibration = project_chunk_followup(calibration)
        if test is not None:
            test = project_chunk_followup(test)
    report = score(calibration, test, calibrate_fpr=args.calibrate_fpr,
                   use_memory=args.residual_memory, use_typed=args.score_typed)
    report["decision_configuration"] = {
        "minimum_agreement": args.minimum_agreement, "calibrate_fpr": args.calibrate_fpr,
        "consolidate_views": args.consolidate_views,
        "separate_review_decisions": args.separate_review_decisions,
        "confirm_original_cells": args.confirm_original_cells,
        "typed_decision": args.score_typed,
    }
    if test is not None:
        report["superiority_gate"] = superiority_gate(report)
    if test is not None and args.residual_memory:
        no_memory = score(calibration, test, calibrate_fpr=args.calibrate_fpr)
        report["same_evidence_without_residual_memory"] = {
            "threshold": no_memory["threshold"],
            **{part: no_memory["results"][part]["dream"] for part in ("all", "long_8k_plus")
               if part in no_memory["results"]},
        }
    if args.memory_learning_curve:
        if test is None:
            parser.error("--memory-learning-curve requires a held-out test")
        report["memory_learning_curve"] = memory_learning_curve(
            calibration, test, args.calibrate_fpr, args.residual_memory,
        )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mode": report["mode"], "all": report["results"]["all"],
                      "long": report["results"].get("long_8k_plus")}, indent=2))


if __name__ == "__main__":
    main()
