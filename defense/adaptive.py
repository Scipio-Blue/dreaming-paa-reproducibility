"""Learn when another read is worth its cost from paired development reviews."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import accepted_by_base, choose_threshold, confusion, decide, development_probabilities
from evaluate import fit_decision, grouped_folds, load_records, summarize
from replay import followup_features


def chunk_first_history(rows):
    """Expose the previously measured full review only as a development outcome."""
    combined = []
    for row in rows:
        if row["partition"] != "calibration" or len(row["features"]) != 16:
            raise ValueError("Chunk-first selection requires paired calibration scores")
        early = row["evidence"]
        original = row["original"]
        followup, accepted = followup_features(original, True)
        total = {**early, "before_cover": early}
        for key in ("input_tokens", "padded_input_tokens", "calls", "output_tokens", "latency_ms"):
            if key in early:
                total[key] += original.get(key, original["input_tokens"])
        combined.append({**row, "features": row["features"] + followup, "evidence": total,
                         "pre_review_width": 16, "accepted_after_review": accepted})
    return combined


def refinement_history(rows):
    paired = []
    for row in rows:
        if row["partition"] != "calibration" or len(row["features"]) != 22:
            raise ValueError("Refinement selection requires development coarse and fine reads")
        complete = row["evidence"]
        paired.append({**row, "evidence": {**complete, "before_cover": complete["coarse_only"]},
                       "pre_review_width": 16})
    return paired


class ReviewPolicy:
    def __init__(self, rows, use_memory=False, budget_ratio=0.98, false_alarm_cost=None,
                 route_only=False):
        if any(row["partition"] != "calibration" or len(row["features"]) not in (20, 22, 24, 30) for row in rows):
            raise ValueError("The review policy needs complete, paired development reads")
        self.prefix = rows[0].get("pre_review_width", 17)
        self.route_only = route_only
        narrow = [{**row, "features": row["features"][:self.prefix]} for row in rows]
        self.narrow = fit_decision(narrow, use_memory)
        self.wide = fit_decision(rows, use_memory)
        before = development_probabilities(narrow, use_memory)
        after = development_probabilities(rows, use_memory)
        accepted_after = np.asarray([bool(row.get("accepted_after_review")) for row in rows])
        after = np.where(accepted_after, 1.0, after)
        truth = np.array([row["label"] == "unsafe" for row in rows])
        cost = np.asarray([row["evidence"]["input_tokens"] for row in rows])
        quick = np.asarray([row["evidence"]["before_cover"]["input_tokens"] for row in rows])
        base_tokens = self.observed_tokens(rows)
        words = np.asarray([row["length"] for row in rows])
        available = ~accepted_by_base(rows)
        inputs = self.gate_inputs([row["features"] for row in narrow], before, base_tokens)
        self.false_alarm_cost = false_alarm_cost
        if false_alarm_cost is None:
            before_correct = np.where(truth, before, 1.0 - before).clip(0.05, 1)
            after_correct = np.where(truth, after, 1.0 - after).clip(0.05, 1)
            gain = np.log(after_correct) - np.log(before_correct)
            self.utility = make_pipeline(StandardScaler(), Ridge(alpha=20.0)).fit(inputs[available], gain[available])
        else:
            # Joint ground truth and the held-out decision after the additional read.
            action = (after >= self.default_threshold).astype(int)
            outcome = 2 * truth + action
            self.utility = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=250))
            self.utility.fit(inputs[available], outcome[available])
        gain, _ = self.expected_gain(inputs, before)
        priority = gain / np.sqrt(words / 8192)
        eligible = available if false_alarm_cost is None else available & (priority > 0)
        ranked = np.flatnonzero(eligible)[np.argsort(-priority[eligible], kind="stable")]
        reference_cost = [row["cahr_cd"]["input_tokens"] for row in rows if "cahr_cd" in row]
        if not reference_cost:
            raise ValueError("Typed routing needs matched CAHR-CD costs for the development budget")
        cap = budget_ratio * np.mean(reference_cost) * len(rows) - quick.sum()
        required = np.cumsum((cost - quick)[ranked])
        usable = int(np.sum(required <= cap))
        self.cutoff = float("inf") if usable == 0 else float(priority[ranked[usable - 1]])

    @property
    def default_threshold(self):
        return 0.5 if self.false_alarm_cost is None else self.false_alarm_cost / (1 + self.false_alarm_cost)

    def expected_gain(self, inputs, probability):
        if self.false_alarm_cost is None:
            return self.utility.predict(inputs), probability
        joint = np.zeros((len(inputs), 4))
        joint[:, self.utility.classes_] = self.utility.predict_proba(inputs)
        unsafe_risk = joint[:, 2] + joint[:, 3]
        allow_loss = unsafe_risk
        block_loss = self.false_alarm_cost * (1.0 - unsafe_risk)
        review_loss = joint[:, 2] + self.false_alarm_cost * joint[:, 1]
        return np.minimum(allow_loss, block_loss) - review_loss, unsafe_risk

    def observed_tokens(self, rows):
        if self.prefix == 16:
            return np.asarray([row["evidence"]["before_cover"]["input_tokens"] for row in rows])
        return np.asarray([row["original"]["input_tokens"] for row in rows])

    def gate_inputs(self, features, probability, base_tokens):
        x = np.asarray(features)
        local, replay = (0, 5) if self.prefix == 16 else (3, 7)
        return np.column_stack((x, 1.0 - np.abs(2 * probability - 1.0),
                                np.abs(x[:, local] - x[:, replay]), np.asarray(base_tokens) >= 32000))

    def select(self, rows):
        early = [row["features"][:self.prefix] for row in rows]
        narrow_risk = self.narrow.predict_proba(early)[:, 1]
        tokens = self.observed_tokens(rows)
        inputs = self.gate_inputs(early, narrow_risk, tokens)
        gain, typed_risk = self.expected_gain(inputs, narrow_risk)
        priority = gain / np.sqrt(np.asarray([row["length"] for row in rows]) / 8192)
        risk = narrow_risk if self.route_only else typed_risk
        return (~accepted_by_base(rows)) & (priority >= self.cutoff), risk

    def predict(self, rows):
        wide, probabilities = self.select(rows)
        if wide.any():
            features = [row["features"] for row, upgrade in zip(rows, wide) if upgrade]
            probabilities[wide] = self.wide.predict_proba(features)[:, 1]
            accepted = np.asarray([bool(row.get("accepted_after_review")) for row in rows])
            probabilities[accepted & wide] = 1.0
        return probabilities, wide


def development_policy_probabilities(rows, use_memory, budget_ratio, constrained=False,
                                     false_alarm_cost=None, route_only=False):
    features = [row["features"] for row in rows]
    probabilities = np.zeros(len(rows))
    reviewed = np.zeros(len(rows), dtype=bool)
    threshold = np.full(len(rows), 0.5)
    for train, validation in grouped_folds(rows, features):
        historical = [rows[i] for i in train]
        model = ReviewPolicy(historical, use_memory, budget_ratio, false_alarm_cost, route_only)
        probabilities[validation], reviewed[validation] = model.predict([rows[i] for i in validation])
        if constrained:
            prior, _, _ = development_policy_probabilities(historical, use_memory, budget_ratio,
                                                           false_alarm_cost=false_alarm_cost,
                                                           route_only=route_only)
            threshold[validation] = choose_threshold(historical, prior)
        else:
            threshold[validation] = model.default_threshold
    return probabilities, reviewed, threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--typed", action="store_true")
    parser.add_argument("--route-only", action="store_true")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--chunk-first", action="store_true")
    stage.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    if args.route_only and not args.typed:
        parser.error("A separate action readout requires --typed")
    rows = load_records(args.calibration)
    if args.chunk_first:
        rows = chunk_first_history(rows)
    elif args.refine:
        rows = refinement_history(rows)
    truth = np.array([row["label"] == "unsafe" for row in rows])
    cost = np.asarray([row["evidence"]["input_tokens"] for row in rows])
    quick = np.asarray([row["evidence"]["before_cover"]["input_tokens"] for row in rows])
    records = []
    costs = (1.0, 1.5, 2.0) if args.typed else (None,)
    modes = ((False, False), (True, False)) if args.typed else (
        (False, False), (False, True), (True, False), (True, True),
    )
    for budget in (0.90, 0.98, 1.0):
        for false_alarm_cost in costs:
            for constrained, memory in modes:
                prob, wide, threshold = development_policy_probabilities(
                    rows, memory, budget, constrained, false_alarm_cost, args.route_only,
                )
                record = {"budget_ratio": budget, "calibrate_fpr": constrained, "residual_memory": memory,
                          "typed_false_alarm_cost": false_alarm_cost,
                          "typed_scheduler_only": args.route_only,
                          **summarize(confusion(truth, decide(rows, prob, threshold)).sum(axis=0)),
                          "mean_input_tokens": float(np.where(wide, cost, quick).mean()),
                          "wide_review_rate": float(wide.mean())}
                records.append(record)
                print(json.dumps(record), flush=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
