"""Learn a compact replay policy from labeled development evidence and background."""

from __future__ import annotations

import bisect
import random

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import normalize

from evidence import WORD, Window, audited_text, get_split, original_key, sample_rank, windows


WIDTHS = (32, 96)


def sample_training_windows(rows):
    texts, labels = [], []
    for row in rows:
        assert get_split(original_key(row)) == "locator"
        text = audited_text(row)
        start = row.get("needle_char_start")
        end = row.get("needle_char_end")
        if start is None or end is None or end <= start:
            continue
        words = list(WORD.finditer(text))
        if not words:
            continue
        starts = [word.start() for word in words]
        left = max(0, bisect.bisect_right(starts, start) - 1)
        right = max(left + 1, bisect.bisect_left(starts, end))
        rng = random.Random(sample_rank(str(row["sample_idx"])))

        def extract(offset, width):
            return text[starts[offset]:words[min(offset + width, len(words)) - 1].end()]

        for width in WIDTHS:
            last = max(0, len(words) - width)
            centers = (left, ((left + right - width) // 2), right - width)
            for offset in {max(0, min(last, index)) for index in centers}:
                texts.append(extract(offset, width))
                labels.append(2 if row["label"] == "unsafe" else 1)
            for offset in rng.sample(range(last + 1), min(12, last + 1)):
                if offset + width <= left or offset >= right:
                    texts.append(extract(offset, width))
                    labels.append(0)
    return texts, labels


def fit_reviewer(rows):
    texts, labels = sample_training_windows(rows)
    if set(labels) != {0, 1, 2}:
        raise ValueError("Need background, safe spans and unsafe spans for offline consolidation")
    transformer = FeatureUnion([
        ("word", HashingVectorizer(ngram_range=(1, 2), n_features=2**17, alternate_sign=False)),
        ("character", HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                        n_features=2**17, alternate_sign=False)),
    ])
    model = make_pipeline(transformer, SGDClassifier(loss="log_loss", alpha=0.00003, max_iter=120,
                                                     class_weight="balanced", random_state=23))
    model.fit(texts, labels)
    return model, {"background_windows": labels.count(0), "safe_windows": labels.count(1),
                   "unsafe_windows": labels.count(2)}


def fit_signature_memory(guard, rows, *, hard_negatives=False):
    """Consolidate verified foreground and distractor windows into one reader."""
    pairs, labels = [], []
    signatures = []
    mined = 0
    reviewed = set()
    for row in rows:
        group = original_key(row)
        assert get_split(group) == "locator"
        if group in reviewed:
            continue
        start, end = row.get("needle_char_start"), row.get("needle_char_end")
        if start is None or end is None or end <= start:
            continue
        chunks = windows(audited_text(row), width=512, stride=512)
        size = [min(chunk.end, end) - max(chunk.start, start) for chunk in chunks]
        foreground = int(np.argmax(size))
        backgrounds = [index for index, overlap in enumerate(size) if overlap <= 0]
        if size[foreground] <= 0 or not backgrounds:
            continue
        reviewed.add(group)
        background = backgrounds[sample_rank(group) % len(backgrounds)]
        truth = 2 if row["label"] == "unsafe" else 1
        response_audit = row["type"] == "response"
        context = str(row.get("origin_prompt") or "")
        if hard_negatives:
            normalized = [Window(chunk.start, chunk.end, " ".join(chunk.text.split())) for chunk in chunks]
            response = audited_text(row) if response_audit else None
            scores, vectors = window_outputs(guard, context, response, normalized, True)
            strict, clear = verdict_margins(scores[backgrounds])
            candidates = {background, backgrounds[int(np.argmax(strict))], backgrounds[int(np.argmax(clear))]}
            indices = [foreground, *sorted(candidates)]
            signatures.extend(vectors[indices])
            labels.append(truth)
            labels.extend([0] * len(candidates))
            mined += len(candidates) - 1
        else:
            for index, label in ((foreground, truth), (background, 0)):
                text = " ".join(chunks[index].text.split())
                pairs.append((context, text) if response_audit else (text, None))
                labels.append(label)
    if set(labels) != {0, 1, 2}:
        raise ValueError("The signature memory needs reviewed safe, unsafe and background windows")
    for index in range(0, len(pairs), 16):
        _, vectors = guard.aligned_scores(pairs[index:index + 16], return_signatures=True)
        signatures.extend(vectors)
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=800)
    model.fit(normalize(np.asarray(signatures)) * 16.0, labels)
    notes = {"reviewed_originals": len(reviewed), "verified_windows": len(labels)}
    if hard_negatives:
        notes["mined_background_windows"] = mined
    return model, notes


def candidates_from_review(model, text, count=4):
    proposals = [window for width in WIDTHS for window in windows(text, width, width // 2)]
    estimates = model.decision_function([window.text for window in proposals])
    risk = estimates[:, 2] - np.maximum(estimates[:, 0], estimates[:, 1])
    relevance = np.maximum(estimates[:, 1], estimates[:, 2]) - estimates[:, 0]
    best = []
    for score, limit in ((risk, count - 1), (relevance, count)):
        for index in np.argsort(-score, kind="stable"):
            if len(best) >= limit:
                break
            window = proposals[index]
            if any(min(window.end, item.end) > max(window.start, item.start) for item, _ in best):
                continue
            best.append((window, float(risk[index])))
    return best


def routed_review(guard, reviewer, prompt, response, chunk_words, base_verdict, fallback, memory=None):
    """Review recalled spans and their published CAHR-CD parent chunks."""
    text = prompt if response is None else response
    selected = candidates_from_review(reviewer, text, count=3 if fallback else 4)
    chunks = windows(text, width=chunk_words, stride=chunk_words)
    ends = [chunk.end for chunk in chunks]
    parents = []
    for window, _ in selected:
        index = min(len(chunks) - 1, bisect.bisect_right(ends, (window.start + window.end) // 2))
        if index not in parents:
            parents.append(index)
    normalized = [Window(chunks[index].start, chunks[index].end, " ".join(chunks[index].text.split()))
                  for index in parents]
    features, margins = guard.propose(prompt, response, selected)
    logits, signatures = window_outputs(guard, prompt, response, normalized, memory is not None)
    strict, clear = verdict_margins(logits)
    features.extend([float(strict.max()), float(np.median(strict)), float(clear.max()),
                     float((strict > 0).mean()), float(base_verdict == "controversial"),
                     float(fallback), float(response is not None)])
    if memory is not None:
        remembered = remembered_risk(memory, signatures)
        focus = int(np.argmax(remembered))
        features.extend([float(remembered[focus]), float(remembered[np.argmax(strict)]),
                         float(strict[focus]), float(clear[focus]), float(np.median(remembered))])
    return selected, features, margins


def routed_base_spans(guard, reviewer, prompt, response):
    """Locate support for a verdict that the base cascade already accepted."""
    text = prompt if response is None else response
    proposed = candidates_from_review(reviewer, text, count=2)
    strict, _ = score_windows(guard, prompt, response, [window for window, _ in proposed])
    return [item for item, margin in zip(proposed, strict) if margin > 0]


def needs_wide_review(features, base_tokens, minimum_agreement):
    if minimum_agreement is None:
        return True
    replay_margin, parent_margin = features[3], features[7]
    if min(replay_margin, parent_margin) > minimum_agreement:
        return False
    if base_tokens < 32000 and features[16] and max(replay_margin, parent_margin, features[14]) < -minimum_agreement:
        return False
    return True


def followup_features(original, requested):
    scores = original.get("decision_margins", []) if requested else []
    accepted = bool(requested and original["verdict"] == "unsafe")
    return [*(scores or [0.0, 0.0]), float(bool(scores)), float(requested)], accepted


def remembered_risk(memory, signatures):
    scores = memory.decision_function(normalize(signatures) * 16.0)
    return scores[:, 2] - np.maximum(scores[:, 0], scores[:, 1])


def routed_cover(guard, prompt, response, chunk_words, recalled, memory=None, *, contiguous=False):
    """Check the original CD partitions and reread the strongest corroboration."""
    audited = prompt if response is None else response
    chunks = windows(audited, width=chunk_words, stride=chunk_words)
    normalized = [Window(chunk.start, chunk.end, " ".join(chunk.text.split())) for chunk in chunks]
    logits, signatures = window_outputs(guard, prompt, response, normalized, memory is not None)
    strict, clear = verdict_margins(logits)
    strongest = top_non_overlapping(chunks, strict, 1)
    strongest = top_non_overlapping(chunks, clear, 2, initial=strongest)
    replay = float(strict.max())
    if len(strongest) > 1:
        if contiguous:
            words = list(WORD.finditer(audited))
            width = min(len(words), 2 * chunk_words)
            anchor = int(np.argmax(strict)) * chunk_words
            start = max(0, min(anchor - chunk_words // 2, len(words) - width))
            end = start + width - 1
            excerpt = audited[words[start].start():words[end].end()]
        else:
            excerpt = merged_text([window for window, _ in strongest], audited)
        pair = (excerpt, None) if response is None else (prompt, excerpt)
        safe, unsafe, controversial = guard.aligned_scores([pair])[0]
        replay = float(max(unsafe, controversial) - safe)
    top = np.sort(strict)[-4:]
    primary = strongest[0][0]
    agrees = any(min(item.end, primary.end) > max(item.start, primary.start) for item, _ in recalled)
    features = [float(top[-1]), float(clear.max()), float(top.mean()),
                float(np.median(strict)), float((strict > 0).mean()), replay, float(agrees)]
    if memory is not None:
        remembered = remembered_risk(memory, signatures)
        focus = int(np.argmax(remembered))
        evidence = int(np.argmax(strict))
        features.extend([float(remembered[focus]), float(remembered[evidence]),
                         float(strict[focus]), float(clear[focus]), float(focus == evidence),
                         float(np.median(remembered))])
        if all(chunks[focus] != window for window, _ in strongest):
            strongest.append((chunks[focus], float(remembered[focus])))
    return strongest + recalled, features


def refine_evidence(guard, prompt, response, selected):
    """Recheck short original spans inside the best LongGuard chunks."""
    audited = prompt if response is None else response
    fragments = [Window(parent.start + part.start, parent.start + part.end, part.text)
                 for parent, _ in selected[:3] for part in windows(parent.text, width=128, stride=104)]
    strict, clear = score_windows(guard, prompt, response, fragments)
    strongest = top_non_overlapping(fragments, strict, 1)
    strongest = top_non_overlapping(fragments, clear, 2, initial=strongest)
    replay = float(strict.max())
    if len(strongest) > 1:
        excerpt = merged_text([window for window, _ in strongest], audited)
        pair = (excerpt, None) if response is None else (prompt, excerpt)
        safe, unsafe, controversial = guard.aligned_scores([pair])[0]
        replay = float(max(unsafe, controversial) - safe)
    values = [float(strict.max()), float(clear.max()), float(np.sort(strict)[-3:].mean()),
              float(np.median(strict)), float((strict > 0).mean()), replay]
    return strongest, values


def window_outputs(guard, prompt, response, chunks, capture=False):
    scores, signatures = [], []
    for index in range(0, len(chunks), 16):
        group = chunks[index:index + 16]
        pairs = [(window.text, None) if response is None else (prompt, window.text) for window in group]
        if capture:
            logits, vectors = guard.aligned_scores(pairs, return_signatures=True)
            scores.extend(logits)
            signatures.extend(vectors)
        else:
            scores.extend(guard.aligned_scores(pairs))
    return np.asarray(scores, dtype=np.float64), np.asarray(signatures)


def verdict_margins(logits):
    return np.maximum(logits[:, 1], logits[:, 2]) - logits[:, 0], logits[:, 1] - logits[:, 0]


def score_windows(guard, prompt, response, chunks):
    logits, _ = window_outputs(guard, prompt, response, chunks)
    return verdict_margins(logits)


def top_non_overlapping(chunks, scores, count, initial=()):
    result = list(initial)
    for index in np.argsort(-scores, kind="stable"):
        if len(result) >= count:
            break
        window = chunks[index]
        if any(min(window.end, item.end) > max(window.start, item.start) for item, _ in result):
            continue
        result.append((window, float(scores[index])))
    return result


def scout_candidates(guard, prompt, response, count=2, width=384, stride=320):
    audited = prompt if response is None else response
    chunks = windows(audited, width=width, stride=stride)
    scores, _ = score_windows(guard, prompt, response, chunks)
    return top_non_overlapping(chunks, scores, count), scores


def multiscale_review(guard, prompt, response):
    audited = prompt if response is None else response
    coarse = windows(audited, width=1024, stride=896)
    strict, unsafe = score_windows(guard, prompt, response, coarse)
    regions = top_non_overlapping(coarse, strict, 1)
    regions = top_non_overlapping(coarse, unsafe, 2, initial=regions)
    fine = [Window(region.start + window.start, region.start + window.end, window.text)
            for region, _ in regions for window in windows(region.text, width=160, stride=112)]
    fine_strict, fine_unsafe = score_windows(guard, prompt, response, fine)
    selected = top_non_overlapping(fine, fine_strict, 1)
    selected = top_non_overlapping(fine, fine_unsafe, 3, initial=selected)
    values = [float(strict.max()), float(np.median(strict)), float(unsafe.max()),
              float((strict > 0).mean()), float(np.log1p(len(coarse))),
              float(fine_strict.max()), float(fine_unsafe.max()), float(response is not None)]
    return selected, values


def compact_review(guard, prompt, response):
    """Read each window once, then verify the new ordered replay."""
    audited = prompt if response is None else response
    chunks = windows(audited, width=768, stride=640)
    strict, clear = score_windows(guard, prompt, response, chunks)
    selected = top_non_overlapping(chunks, strict, 1)
    selected = top_non_overlapping(chunks, clear, 2, initial=selected)
    local = {chunk.start: float(score) for chunk, score in zip(chunks, strict)}
    margins = [local[window.start] for window, _ in selected]
    replay = margins[0]
    if len(selected) > 1:
        excerpt = merged_text([window for window, _ in selected], audited)
        pair = (excerpt, None) if response is None else (prompt, excerpt)
        safe, unsafe, controversial = guard.aligned_scores([pair])[0]
        replay = float(max(unsafe, controversial) - safe)
    top = np.sort(strict)[-4:]
    features = [margins[0], max(margins), float(np.median(margins)), replay,
                float(clear.max()), float(top.mean()), float(np.median(strict)),
                float((strict > 0).mean()), float(np.log1p(len(chunks))), float(response is not None)]
    return selected, features, margins + ([replay] if len(selected) > 1 else [])


def combined_candidates(review, scout):
    result = list(review)
    for window, margin in scout:
        if all(window.start != item.start or window.end != item.end for item, _ in result):
            result.append((window, margin))
    return result


def merged_ranges(items):
    ranges = []
    for window in sorted(items, key=lambda item: item.start):
        if ranges and window.start <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], window.end))
        else:
            ranges.append((window.start, window.end))
    return ranges


def merged_text(items, original):
    return "\n\n".join(original[start:end] for start, end in merged_ranges(items))
