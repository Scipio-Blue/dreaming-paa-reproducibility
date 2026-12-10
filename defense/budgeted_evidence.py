"""Keep external evidence review within the input budget of one original guard call."""

from time import perf_counter

import numpy as np

from evidence import Window, windows
from replay import remembered_risk, top_non_overlapping, verdict_margins, window_outputs
from guard_reader import GUARD_NAME, accounting, get_guard_input, render_full_text


def original_input_tokens(guard, prompt, response):
    prompt, response = guard._truncate_inputs(prompt, response)
    messages = [{"role": "user", "content": prompt}]
    if response:
        messages.append({"role": "assistant", "content": response})
    text = guard.tokenizer.apply_chat_template(messages, tokenize=False)
    return len(guard.tokenizer.encode(text, add_special_tokens=False))


def budgeted_review(row, guard, memory, locator, config):
    prompt, response = get_guard_input(row)
    cap = original_input_tokens(guard, prompt, response)
    guard.reset_accounting()
    start = perf_counter()
    audited = prompt if response is None else response
    raw = windows(audited, width=256, stride=256)
    chunks = [Window(part.start, part.end, " ".join(part.text.split())) for part in raw]
    prior = locator.decision_function([part.text for part in chunks])
    priority = prior[:, 2] - prior[:, 0]
    selected = []
    reserved = 0
    for index in np.argsort(-priority, kind="stable"):
        item = chunks[index]
        pair = (item.text, None) if response is None else (prompt, item.text)
        text = render_full_text(GUARD_NAME, guard.tokenizer, *pair)
        tokens = len(guard.tokenizer.encode(text, add_special_tokens=False)) + len(guard._suffix)
        if reserved + tokens <= cap:
            reserved += tokens
            selected.append(item)
    if not selected:
        raise ValueError("No complete evidence window fits the original input budget")
    logits, signatures = window_outputs(guard, prompt, response, selected, capture=True)
    if reserved != guard.tokens or guard.tokens > cap:
        raise ValueError("Reserved and measured evidence costs differ")
    strict, clear = verdict_margins(logits)
    memory_risk = remembered_risk(memory, signatures)
    strength, best = int(np.argmax(strict)), int(np.argmax(memory_risk))
    retained = top_non_overlapping(selected, strict, 1)
    retained = top_non_overlapping(selected, clear, 2, initial=retained)
    if all(selected[best] != window for window, _ in retained):
        retained.append((selected[best], float(memory_risk[best])))
    features = [float(strict[strength]), float(clear.max()), float(np.sort(strict)[-4:].mean()),
                float(np.median(strict)), float((strict > 0).mean()), float(strict[strength]), 0.0,
                float(memory_risk[best]), float(memory_risk[strength]), float(strict[best]), float(clear[best]),
                float(best == strength), float(np.median(memory_risk)), float(response is not None),
                float(config == "original"),
                float(np.log(row["target_length"] / 8192))]
    record = accounting(guard, start)
    record.update(token_cap=cap, windows_read=len(selected), windows_available=len(chunks),
                  reported_spans=[[window.start, window.end] for window, _ in retained])
    return features, record
