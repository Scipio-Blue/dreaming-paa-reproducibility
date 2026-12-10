"""Train local evidence decisions on completed waves and freeze a new comparison."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from evaluate import confusion, existing_predictions, grouped_folds, load_records, summarize


def evidence_matrix(rows, expanded=False):
    values = np.asarray([r["features"] for r in rows], dtype=float)
    if values.shape != (len(rows), 16) or not np.isfinite(values).all():
        raise ValueError("Expected the frozen chunk-first evidence layout")
    if not expanded:
        return values
    role = values[:, 13]
    contrasts = np.column_stack((values[:, 0] - values[:, 1], values[:, 5] - values[:, 3],
                                 values[:, 7] - values[:, 12], values[:, 7] - values[:, 8]))
    return np.column_stack((values, contrasts, (2 * role[:, None] - 1) * values[:, [0, 1, 2, 5, 7, 9, 15]]))


def labels(rows):
    return np.asarray([r["label"] == "unsafe" for r in rows])


def fit(rows, name):
    expanded = name in {"context", "radial", "discordance"}
    counts = Counter(r["group"] for r in rows)
    weight = np.array([1.0 / counts[r["group"]] for r in rows])
    weight *= len(rows) / weight.sum()
    x = evidence_matrix(rows, expanded)
    scale = StandardScaler().fit(x, sample_weight=weight)
    if name == "radial":
        clf = SVC(C=3.0, gamma="scale", kernel="rbf")
    else:
        clf = LogisticRegression(C=0.23 if expanded else 1.0, max_iter=500)
    if name == "discordance":
        disagreements = np.asarray([r.get("archive_disagreed", False) for r in rows])
        weight *= np.where(disagreements, 1.8, 1.0)
    clf.fit(scale.transform(x), labels(rows), sample_weight=weight)
    result = {"family": name, "expanded": expanded, "mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
              "intercept": float(clf.intercept_[0])}
    if name == "radial":
        result.update(support=clf.support_vectors_.tolist(), weights=clf.dual_coef_[0].tolist(),
                      gamma=float(clf._gamma))
    else:
        result["weights"] = clf.coef_[0].tolist()
    return result


def margins(model, rows):
    x = (evidence_matrix(rows, model["expanded"]) - model["mean"]) / model["scale"]
    if "support" in model:
        support = np.asarray(model["support"])
        distance = (x * x).sum(1)[:, None] + (support * support).sum(1) - 2 * x @ support.T
        x = np.exp(-model["gamma"] * np.maximum(0.0, distance))
    return x @ model["weights"] + model["intercept"]


def match_cap(rows):
    matched = [r for r in rows if "cahr_cd" in r and "cahr_ahs" in r]
    target = labels(matched)
    if not target.any() or target.all():
        raise ValueError("Need both classes in the matched LongGuard development rows")
    return min(float(existing_predictions(matched, key)[0][~target].mean())
               for key in ("cahr_cd", "cahr_ahs")) + 0.01


def tune(rows, scores, cap=None):
    target = labels(rows)
    cap = match_cap(rows) if cap is None else cap
    best = None
    for threshold in np.unique(np.r_[scores, np.nextafter(scores.max(), math.inf)]):
        metric = summarize(confusion(target, scores >= threshold).sum(0))
        if metric["safe_fpr"] <= cap:
            rank = (metric["unsafe_f1"], -metric["safe_fpr"], float(threshold))
            if best is None or rank > best:
                best = rank
    return best[-1]


def crossing(rows, name):
    scores = np.zeros(len(rows))
    for train, val in grouped_folds(rows, evidence_matrix(rows)):
        model = fit([rows[i] for i in train], name)
        scores[val] = margins(model, [rows[i] for i in val])
    return scores


def compare(rows, prediction):
    truth = labels(rows)
    return {"all": summarize(confusion(truth, prediction).sum(0)),
            **{role: summarize(confusion(truth[mask], prediction[mask]).sum(0))
               for role in ("prompt", "response")
               if (mask := np.asarray([r["type"] == role for r in rows])).any()}}


def annotate(rows):
    result = []
    for row in rows:
        evidence = row["evidence"]
        typed = evidence.get("typed_policy")
        disagree = typed is not None and typed["full_reviewed"]
        result.append({**row, "archive_disagreed": disagree})
    return result


def study(paths, names):
    waves = {path.name: annotate(load_records(path)) for path in paths}
    all_rows = [r for rows in waves.values() for r in rows]
    report = {"groups": len({r["group"] for r in all_rows}), "rows": len(all_rows),
              "by_wave": {}, "pooled_group_oof": {}}
    for wave, rows in waves.items():
        held_groups = {r["group"] for r in rows}
        training = [r for other, examples in waves.items() if other != wave for r in examples
                    if r["group"] not in held_groups]
        summary = {"fit_rows": len(training), "cap": match_cap(training)}
        for name in names:
            threshold = tune(training, crossing(training, name))
            summary[name] = compare(rows, margins(fit(training, name), rows) >= threshold)
        report["by_wave"][wave] = summary
    for name in names:
        scores = crossing(all_rows, name)
        threshold = tune(all_rows, scores)
        report["pooled_group_oof"][name] = {"threshold": threshold,
                                             **compare(all_rows, scores >= threshold)}
    return report, all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, nargs="+", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--model", choices=("linear", "context", "radial", "discordance"))
    args = parser.parse_args()
    report, rows = study(args.archives, ("linear", "context", "radial", "discordance"))
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    if args.freeze:
        if not args.model or not args.cohort:
            raise ValueError("A frozen decision requires a named model and prospective cohort")
        prospective = json.loads(args.cohort.read_text())
        groups = {r["group"] for r in rows}
        if groups.intersection(r["group"] for r in prospective["cases"]):
            raise ValueError("A prospective original appeared in an archive")
        model = fit(rows, args.model)
        model["threshold"] = report["pooled_group_oof"][args.model]["threshold"]
        frozen = {"model": model, "groups": sorted(groups),
                  "verify_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in [*args.archives, args.cohort, Path(__file__)]}}
        with args.freeze.open("x") as output:
            output.write(json.dumps(frozen, indent=2) + "\n")


if __name__ == "__main__":
    main()
