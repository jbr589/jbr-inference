"""Pure logic of NER/anonymisation inference.

NO dependency on `openvino`/`tokenizers`/`numpy`: this module imports and is tested
from the BASE venv (`tests/test_npu_backend.py`), without installing the `[npu]` extra. The
OpenVINO/tokenizers glue (model loading, numpy tensors, HTTP) lives in
`jbr_inference/backends/npu/server.py`, which calls these pure functions for pre/post-processing
—
this is what makes the algorithm (padding, span grouping, anonymisation) testable
without NPU hardware or even without the `[npu]` extra installed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenPrediction:
    """A token with its predicted NER label and its original character span in the
    source text (`(0, 0)` for special/padding tokens, `tokenizers` convention)."""

    label: str
    start: int
    end: int


def pad_or_truncate(ids: list[int], *, seq_len: int, pad_id: int) -> list[int]:
    """Force `ids` to exactly `seq_len` elements.

    Defensive safety net: the NPU compiles only
    static shapes, never a variable length. The tokenizer (`enable_padding`/
    `enable_truncation`, see `server.py`) already applies this upstream; this function
    remains the last line of defence, never bypassed before inference.
    """
    if len(ids) >= seq_len:
        return ids[:seq_len]
    return ids + [pad_id] * (seq_len - len(ids))


def build_attention_mask(real_length: int, *, seq_len: int) -> list[int]:
    """Attention mask for `real_length` real tokens on a frozen `seq_len` shape
    (the rest is padding, masked to 0)."""
    real = max(0, min(real_length, seq_len))
    return [1] * real + [0] * (seq_len - real)


def extract_entities(
    predictions: list[TokenPrediction], *, text: str, outside_label: str = "O"
) -> list[dict[str, object]]:
    """Group consecutive tokens carrying the same NER label into entities
    `{text, label, start, end}` (character offsets in `text`).

    Ignores special/padding tokens (span `(0, 0)`) and the `outside_label` label.
    **IO** scheme of the chosen model (labels `I-PER`/`I-LOC`/`I-ORG`/`I-MISC`, with no
    `B-`/`I-` distinction for the start of an entity): two adjacent entities of the SAME type
    merge into a single span, a known and documented limit of the model
    (`jbr_inference/backends/npu/README.md`), not a bug of this function.

    The first subword of an entity carries, with this SentencePiece tokenizer (marker
    `▁`), an offset that includes the preceding space (e.g. `(12, 24)` for `" Jean Dupont"`);
    `_span` trims the span to `text.strip()` so as never to return a leading space
    (anonymisation, see `anonymize_text`, thus stays consistent with the original
    punctuation).
    """
    entities: list[dict[str, object]] = []
    label: str | None = None
    start: int | None = None
    end: int | None = None

    def _span(label: str, start: int, end: int) -> dict[str, object]:
        stripped = text[start:end].strip()
        start += text[start:end].find(stripped) if stripped else 0
        end = start + len(stripped)
        return {"text": stripped, "label": label, "start": start, "end": end}

    for pred in predictions:
        is_special = pred.start == 0 and pred.end == 0
        boundary = is_special or pred.label == outside_label
        if boundary or pred.label != label:
            if label is not None and start is not None and end is not None:
                entities.append(_span(label, start, end))
            label, start, end = (
                (None, None, None) if boundary else (pred.label, pred.start, pred.end)
            )
        else:
            end = pred.end

    if label is not None and start is not None and end is not None:
        entities.append(_span(label, start, end))

    return entities


def anonymize_text(text: str, entities: list[dict[str, object]]) -> str:
    """Replace each entity span with `[LABEL]`.

    Applies the replacements from the end of the text towards the start so that the offsets of
    the spans not yet processed stay valid during construction.
    """
    result = text
    for entity in sorted(entities, key=lambda e: int(e["start"]), reverse=True):
        start = int(entity["start"])
        end = int(entity["end"])
        result = f"{result[:start]}[{entity['label']}]{result[end:]}"
    return result
