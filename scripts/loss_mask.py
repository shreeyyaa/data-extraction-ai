"""Reference implementation of how the FATURA2 `loss_mask` must be applied in NER training.

Dependency-free on purpose (no torch/transformers) so it can be unit-tested anywhere.
The future training code must call `word_labels_to_token_labels` (or reproduce its
behaviour exactly) when it turns word-level BIO tags into sub-token label ids.

Contract (also documented in docs/DATASET_PREPARATION_REPORT.md):
  * `ner_tags` is never changed. `loss_mask[i] == 0` means "the tag of word i is unreliable".
  * Every sub-token of a masked word gets label id IGNORE_INDEX (-100), whatever the
    sub-token labelling policy is. PyTorch CrossEntropyLoss(ignore_index=-100) then skips it.
  * Masked words are NOT removed from the input: the model still sees them as context.
  * Evaluation (seqeval etc.) must skip masked words in both predictions and references.
"""

from __future__ import annotations

from typing import Sequence

IGNORE_INDEX = -100


def validate_loss_mask(tokens: Sequence[str], ner_tags: Sequence[str], loss_mask: Sequence[int]) -> None:
    """Raise ValueError if the mask is malformed or hides a real entity tag."""
    if not (len(tokens) == len(ner_tags) == len(loss_mask)):
        raise ValueError("tokens, ner_tags and loss_mask must have the same length")
    if any(type(m) is not int or m not in (0, 1) for m in loss_mask):
        raise ValueError("loss_mask values must be the integers 0 or 1 (booleans and floats are rejected)")
    if any(m == 0 and t != "O" for m, t in zip(loss_mask, ner_tags)):
        raise ValueError("a masked word must carry the tag 'O'")


def word_labels_to_token_labels(
    word_label_ids: Sequence[int],
    loss_mask: Sequence[int],
    word_ids: Sequence[int | None],
    label_all_subtokens: bool = False,
) -> list[int]:
    """Map word-level label ids to sub-token label ids, applying the loss mask.

    `word_ids` is the output of a HF fast tokenizer's `encoding.word_ids()`
    (None for special tokens such as [CLS]/[SEP]/padding).
    """
    if len(word_label_ids) != len(loss_mask):
        raise ValueError("word_label_ids and loss_mask must have the same length")
    out: list[int] = []
    prev: int | None = None
    for w in word_ids:
        if w is None:
            out.append(IGNORE_INDEX)  # special token / padding
        elif loss_mask[w] == 0:
            out.append(IGNORE_INDEX)  # ambiguous word: ignore every sub-token
        elif w != prev or label_all_subtokens:
            out.append(word_label_ids[w])
        else:
            out.append(IGNORE_INDEX)  # non-first sub-token, first-only policy
        prev = w
    return out


def unmasked_word_indices(loss_mask: Sequence[int]) -> list[int]:
    """Word indices that may be scored during evaluation."""
    return [i for i, m in enumerate(loss_mask) if m == 1]
