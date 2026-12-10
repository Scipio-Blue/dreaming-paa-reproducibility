"""Add an offline lexical review to the frozen budgeted evidence pipeline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from archived_decisions import labels, match_cap, tune
from evaluate import confusion, grouped_folds, load_records, summarize
from external_decisions import features, score
from release_catalog import RELEASES


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


WORD = HashingVectorizer(ngram_range=(1, 2), n_features=2**16, alternate_sign=False)
CHARACTERS = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 4), n_features=2**16, alternate_sign=False)
TEXT_WEIGHT = 4.0


def vectors(rows, source, dataset, auxiliary):
    identities = {r.ident: r for r in RELEASES[dataset](source, auxiliary)}
    text = []
    for row in rows:
        original = identities[row["sample_idx"]]
        audited = original.prompt if original.response is None else original.response
        if len(audited.split()) != row["length"] or original.unsafe != (row["label"] == "unsafe"):
            raise ValueError("The audit trace and dataset row differ")
        text.append(audited)
    return features(rows, "dreaming"), hstack([WORD.transform(text), CHARACTERS.transform(text)], format="csr")


def combined(numeric, sparse, mean, scale):
    return hstack([csr_matrix((numeric - mean) / scale), sparse * TEXT_WEIGHT], format="csr")


def fit(numeric, sparse, target):
    scale = StandardScaler().fit(numeric)
    x = combined(numeric, sparse, scale.mean_, scale.scale_)
    clf = LogisticRegression(C=0.17, solver="liblinear", random_state=20261128).fit(x, target)
    return scale, clf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "cohort", "policy", "text-head"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--auxiliary", type=Path)
    parser.add_argument("--text-only", action="store_true", help="Run a post hoc lexical-only ablation")
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--development", type=Path)
    phase.add_argument("--test", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cohort = json.loads(args.cohort.read_text())
    frozen = json.loads(args.policy.read_text())
    if frozen["cohort_sha256"] != digest(args.cohort) or cohort["source_sha256"] != digest(args.source):
        raise ValueError("The input must match the frozen cohort and original release")
    if cohort.get("auxiliary_sha256") != (digest(args.auxiliary) if args.auxiliary else None):
        raise ValueError("The validation data must match the frozen release")
    rows = load_records(args.development or args.test)
    fold = "calibration" if args.development else "test"
    expected = [(r["sample_idx"], r["group"]) for r in cohort["cases"] if r["partition"] == fold]
    if expected != [(r["sample_idx"], r["group"]) for r in rows] or any(r["partition"] != fold for r in rows):
        raise ValueError("Rows do not match the frozen external cohort")
    numeric, text = vectors(rows, args.source, cohort["dataset"], args.auxiliary)
    if args.text_only:
        numeric = np.zeros((len(rows), 1))
    target = labels(rows)
    if args.development:
        if frozen["fit_sha256"] != digest(args.development):
            raise ValueError("The alternate head needs the same development records")
        oof = np.zeros(len(rows))
        for train, validation in grouped_folds(rows, numeric):
            scale, clf = fit(numeric[train], text[train], target[train])
            oof[validation] = clf.decision_function(combined(numeric[validation], text[validation], scale.mean_, scale.scale_))
        threshold = tune(rows, oof, match_cap(rows))
        scale, clf = fit(numeric, text, target)
        diagnostic = summarize(confusion(target, oof >= threshold).sum(axis=0))
        with args.text_head.open("xb") as file:
            np.savez_compressed(file, mean=scale.mean_, scale=scale.scale_, weights=clf.coef_[0], bias=clf.intercept_[0],
                                threshold=threshold, cohort_sha=digest(args.cohort), diagnostic=json.dumps(diagnostic),
                                text_only=args.text_only)
        print(json.dumps(diagnostic))
    else:
        with np.load(args.text_head, allow_pickle=False) as head:
            if str(head["cohort_sha"]) != digest(args.cohort) or set(frozen["fit_groups"]) & {r["group"] for r in rows}:
                raise ValueError("The lexical head and holdout allocation differ")
            if bool(head.get("text_only", False)) != args.text_only:
                raise ValueError("The requested ablation differs from the saved head")
            x = combined(numeric, text, head["mean"], head["scale"])
            prediction = (x @ head["weights"] + head["bias"]) >= head["threshold"]
            diagnostic = json.loads(str(head["diagnostic"]))
        result = score(rows, frozen["models"], additional_dreaming_verdict=prediction)
        if args.text_only:
            for subset in result["subsets"].values():
                lexical = subset["metrics"].pop("dreaming")
                lexical["mean_input_tokens"] = 0.0
                for key in ("annotated_unsafe", "localized_at_3", "detected_and_localized_at_3"):
                    lexical.pop(key, None)
                subset["metrics"]["lexical_only"] = lexical
                subset["pairwise_vs_lexical_only"] = subset.pop("pairwise_vs_dreaming")
                subset["within_original_budget_for_every_record"] = True
                subset.pop("gate_passes")
            result["head"] = "post_hoc_lexical_only"
        else:
            result["head"] = "offline_lexical_with_evidence"
        result.update(lexical_development=diagnostic, lexical_head_sha=digest(args.text_head))
        with args.output.open("x") as file:
            file.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
