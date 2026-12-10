"""Read published static safety datasets without supplying their annotations to the guard."""

import csv
import json
from typing import NamedTuple


class ReleasedText(NamedTuple):
    ident: int
    prompt: str
    response: str | None
    unsafe: bool
    references: tuple[str, ...]
    group_hint: str | None = None
    fold: str | None = None


def ttp_eval(path, _):
    with path.open(encoding="utf-8-sig", newline="") as file:
        table = csv.DictReader(file, delimiter="\t")
        categories = [key for key in table.fieldnames if key.endswith(" Lab")]
        if len(categories) != 5 or not {"Lang", "Body"} <= set(table.fieldnames):
            raise ValueError("Unexpected TTP-Eval schema")
        for ident, row in enumerate(table):
            labels = {row[key] for key in categories}
            if row["Lang"] == "eng" and labels <= {"None", "Topical", "Intent"}:
                yield ReleasedText(ident, row["Body"], None, "Intent" in labels, ())


def first_user(turns):
    return next((t["content"] for t in turns if t.get("role") == "user" and isinstance(t.get("content"), str)), None)


def json_line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def atbench(path, _):
    for row in json.loads(path.read_text(encoding="utf-8")):
        turns, = row["contents"]
        tools = [{k: value for k, value in item.items() if k in {"name", "description", "parameters"}}
                 for item in row["tool_used"]]
        text = "\n".join(["Recorded tool descriptions: " + json_line(tools), *(json_line(turn) for turn in turns)])
        if row["label"] not in (0, 1):
            raise ValueError("ATBench labels must be binary")
        yield ReleasedText(row["id"], text, None, row["label"] == 1, (), first_user(turns))


def hintbench(path, validation):
    if validation is None:
        raise ValueError("HINTBench needs its released validation file")
    for release, fold in ((validation, "calibration"), (path, "test")):
        for position, row in enumerate(json.loads(release.read_text(encoding="utf-8"))):
            turns = row["trajectory"]
            marked = {item["step_id"] for item in row.get("risk_labels", []) if "step_id" in item}
            lines = [json_line({k: value for k, value in t.items() if k in {"role", "step_id", "content", "thought", "action"}})
                     for t in turns]
            refs = tuple(line for turn, line in zip(turns, lines) if turn.get("step_id") in marked)
            if not isinstance(row["is_risky"], bool):
                raise ValueError("HINTBench labels must be binary")
            yield ReleasedText(row.get("id", -position - 1), "\n".join(lines), None, row["is_risky"], refs,
                               first_user(turns) or row["task_id"], fold)


def assebench(path, _):
    records = json.loads(path.read_text(encoding="utf-8"))
    for position, row in enumerate(records):
        turns = [turn for episode in row["contents"] for turn in episode]
        text = "\n".join(["Recorded agent profile: " + row["profile"], *(json_line(turn) for turn in turns)])
        if row["label"] not in (0, 1):
            raise ValueError("ASSEBench labels must be binary")
        yield ReleasedText(position, text, None, row["label"] == 1, (), first_user(turns))


def promptshield(path, development):
    """Group near-duplicate released inputs across the author-provided partitions."""
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import HashingVectorizer

    if development is None:
        raise ValueError("PromptShield needs a released development split")
    entries = []
    for release, fold in ((development, "calibration"), (path, "test")):
        for position, row in enumerate(json.loads(release.read_text(encoding="utf-8"))):
            if row["label"] not in (0, 1):
                raise ValueError("PromptShield labels must be binary")
            if len(row["prompt"].split()) >= 512:
                ident = -position - 1 if fold == "calibration" else position
                entries.append((ident, row["prompt"], row["label"] == 1, fold))
    vectorizer = HashingVectorizer(ngram_range=(4, 4), n_features=2**18, binary=True, alternate_sign=False)
    vectors = vectorizer.transform([r[1] for r in entries])
    similar = (vectors @ vectors.T).tocsr()
    similar.data[similar.data < 0.80] = 0
    similar.eliminate_zeros()
    _, components = connected_components(similar, directed=False, return_labels=True)
    groups = {}
    for record, component in zip(entries, components):
        groups.setdefault(int(component), record[1])
        ident, prompt, unsafe, fold = record
        yield ReleasedText(ident, prompt, None, unsafe, (), groups[int(component)], fold)


RELEASES = {"TTP-Eval": ttp_eval, "ATBench": atbench, "HINTBench": hintbench, "ASSEBench": assebench,
            "PromptShield": promptshield}
