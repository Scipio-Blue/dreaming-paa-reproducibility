"""Load the frozen guard and score supplied text for defensive evidence review."""

from pathlib import Path
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

UPSTREAM = os.environ.get("LONGGUARD_REPO")
if UPSTREAM:
    sys.path.insert(0, str(Path(UPSTREAM).resolve()))

from longguard.guards.alignment import decision_query_suffix_ids, label_token_ids, render_full_text
from longguard.guards.base import dtype_kwargs
from longguard.guards.models import Qwen3GuardGen
from longguard.methods.base import get_guard_input


GUARD_NAME = "Qwen3Guard-Gen-8B"
LABELS = ("safe", "unsafe", "controversial")


class EvidenceGuard(Qwen3GuardGen):
    def __init__(self, checkpoint, device):
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, device_map=device, **dtype_kwargs("auto")
        ).eval()
        self._calibrate_template_overhead()
        self._suffix = decision_query_suffix_ids(self.tokenizer, GUARD_NAME)
        label_ids = label_token_ids(self.tokenizer, GUARD_NAME)
        if any(not label_ids[label] for label in LABELS):
            raise ValueError("Could not align verdict tokens")
        self._labels = [torch.tensor(label_ids[label], device=self.model.device) for label in LABELS]
        self.reset_accounting()

    def reset_accounting(self):
        self.tokens = 0
        self.padded_tokens = 0
        self.calls = 0
        self.generated_tokens = 0

    @torch.inference_mode()
    def aligned_scores(self, pairs, *, return_signatures=False):
        """Read the same aligned decision position as the upstream AHS method."""
        seqs = []
        for prompt, response in pairs:
            rendered = render_full_text(GUARD_NAME, self.tokenizer, prompt, response)
            seqs.append(self.tokenizer.encode(rendered, add_special_tokens=False) + self._suffix)
        longest = max(map(len, seqs))
        pad = self.tokenizer.pad_token_id
        padded = torch.tensor([[pad] * (longest - len(ids)) + ids for ids in seqs], device=self.model.device)
        mask = torch.tensor([[False] * (longest - len(ids)) + [True] * len(ids) for ids in seqs], device=self.model.device)
        positions = (mask.long().cumsum(1) - 1).clamp_min(0)
        signatures = []
        hook = None
        if return_signatures:
            def remember(_, inputs, output):
                signatures.append(output[:, -1].detach().float())

            hook = self.model.model.norm.register_forward_hook(remember)
        try:
            logits = self.model(padded, attention_mask=mask, position_ids=positions, use_cache=False,
                                logits_to_keep=1).logits[:, 0].float()
        finally:
            if hook is not None:
                hook.remove()
        self.tokens += sum(map(len, seqs))
        self.padded_tokens += padded.numel()
        self.calls += len(seqs)
        scores = torch.stack([logits.index_select(1, ids).amax(1) for ids in self._labels], dim=1)
        values = scores.cpu().numpy()
        if return_signatures:
            return values, signatures[0].cpu().numpy()
        return values


def accounting(guard, started, verdict=None):
    record = {"input_tokens": guard.tokens, "padded_input_tokens": guard.padded_tokens, "calls": guard.calls,
              "output_tokens": guard.generated_tokens, "latency_ms": 1000 * (time.perf_counter() - started)}
    if verdict is not None:
        record["verdict"] = verdict
    return record
