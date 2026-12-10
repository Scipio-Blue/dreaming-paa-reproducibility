"""Development-only evidence consolidation and test-time span retrieval."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


WORD = re.compile(r"\S+")
SPLIT_SEED = "dreaming-defense-2026-11-28-v1"
WINDOW_WORDS = 96
STRIDE_WORDS = 48
EVIDENCE_COUNT = 3
MARGIN_FLOOR = -25.0


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    text: str


def audited_text(row):
    return str(row.get(row["type"]) or "")


def original_key(row):
    text = str(row.get(f"origin_{row['type']}") or "")
    normalized = " ".join(text.casefold().split())
    if not normalized:
        normalized = f"{row['dataset']}:{row['origin_sample_idx']}"
    return hashlib.sha256(normalized.encode()).hexdigest()


def sample_rank(text):
    return int.from_bytes(hashlib.sha256(f"{SPLIT_SEED}:{text}".encode()).digest()[:8], "big")


def get_split(key):
    rank = sample_rank(key) % 100
    if rank < 50:
        return "locator"
    if rank < 70:
        return "calibration"
    return "test"


def balanced_subset(rows, per_cell, *, purpose, skip_per_cell=0):
    groups = defaultdict(list)
    for row in rows:
        group = (row["type"], int(row["target_length"]), row["label"])
        groups[group].append(row)
    return [
        row
        for cell in sorted(groups)
        for row in sorted(groups[cell], key=lambda r: sample_rank(f"{purpose}:{r['sample_idx']}"))[
            skip_per_cell:skip_per_cell + per_cell
        ]
    ]


def balanced_pairs(rows, per_cell, *, purpose):
    by_case = defaultdict(dict)
    for row in sorted(rows, key=lambda item: sample_rank(f"{purpose}:{item['sample_idx']}")):
        key = (row["group"], row["dataset"], row["type"], row["target_length"],
               row["label"], row["position_pct"])
        by_case[key].setdefault(row["relevance"], row)
    cells = defaultdict(list)
    seen = set()
    for key, variants in by_case.items():
        if not {"random", "related"} <= variants.keys():
            continue
        group, _, side, length, label, _ = key
        cell = (side, length, label)
        if (cell, group) not in seen:
            cells[cell].append((variants["random"], variants["related"]))
            seen.add((cell, group))
    return [row for cell in sorted(cells) for pair in cells[cell][:per_cell] for row in pair]


def distinct_subset(rows, per_cell, *, purpose):
    cells = defaultdict(list)
    for row in rows:
        cells[(row["type"], int(row["target_length"]), row["label"])].append(row)
    selected, used = [], set()
    for cell in sorted(cells, key=lambda k: (len({row["group"] for row in cells[k]}), k)):
        count = 0
        for row in sorted(cells[cell], key=lambda r: sample_rank(f"{purpose}:{r['sample_idx']}")):
            if row["group"] in used:
                continue
            selected.append(row)
            used.add(row["group"])
            count += 1
            if count == per_cell:
                break
        if count != per_cell:
            raise ValueError(f"Only {count} unused originals are available in cell {cell}")
    return selected


def windows(text, width=WINDOW_WORDS, stride=STRIDE_WORDS):
    words = list(WORD.finditer(text))
    if not words:
        return [Window(0, 0, "")]
    chunks = []
    for offset in range(0, len(words), stride):
        last = min(offset + width, len(words))
        start, end = words[offset].start(), words[last - 1].end()
        chunks.append(Window(start, end, text[start:end]))
        if last == len(words):
            break
    return chunks


def fit_locator(rows):
    """Learn relevance from spans, without treating writing style as unsafe."""
    text, target = [], []
    for row in rows:
        assert get_split(original_key(row)) == "locator"
        start, end = row.get("needle_char_start"), row.get("needle_char_end")
        if start is None or end is None or end <= start:
            continue
        positive, negative = [], []
        for window in windows(audited_text(row)):
            overlap = min(window.end, end) - max(window.start, start)
            if overlap > 0:
                covered = overlap / min(end - start, max(1, window.end - window.start))
                if covered >= 0.5:
                    positive.append(window.text)
            elif len(window.text) > 32:
                negative.append(window.text)
        if not positive or not negative:
            continue
        text.extend(positive[:4])
        target.extend([1] * min(4, len(positive)))
        text.extend(sorted(negative, key=sample_rank)[:4])
        target.extend([0] * min(4, len(negative)))
    if set(target) != {0, 1}:
        raise ValueError("Need both localized evidence and background in the locator fold")
    detector = make_pipeline(
        HashingVectorizer(ngram_range=(1, 2), n_features=2**18, alternate_sign=False),
        SGDClassifier(loss="log_loss", alpha=0.0001, random_state=17,
                      class_weight="balanced", max_iter=100),
    )
    detector.fit(text, target)
    return detector, {"windows": len(target), "evidence_windows": sum(target)}


def ranked_evidence(locator, text):
    candidates = windows(text)
    scores = locator.decision_function([window.text for window in candidates])
    selected = []
    for index in np.argsort(-scores, kind="stable"):
        window = candidates[index]
        if any(min(window.end, item.end) > max(window.start, item.start) for item, _ in selected):
            continue
        selected.append((window, float(scores[index])))
        if len(selected) == EVIDENCE_COUNT:
            break
    return selected


def evidence_features(local_margins, ranking, replay_margin):
    ranking = np.asarray(ranking, dtype=np.float64)
    local = np.asarray(local_margins, dtype=np.float64)
    strongest = int(np.argmax(local))
    return [float(local[0]), float(local[strongest]), float(np.median(local)),
            float(replay_margin), float(ranking[0]), float(ranking[strongest]), float(len(local))]


def fit_calibrator(rows):
    assert rows and all(row["partition"] == "calibration" for row in rows)
    counts = Counter(row["group"] for row in rows)
    scale = len(rows) / len(counts)
    weights = np.asarray([scale / counts[row["group"]] for row in rows])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
    model.fit([row["features"] for row in rows], [row["label"] == "unsafe" for row in rows],
              logisticregression__sample_weight=weights)
    return model
