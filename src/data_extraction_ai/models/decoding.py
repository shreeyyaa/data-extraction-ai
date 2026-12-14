"""Pure-Python BIO decoding (no torch needed, easy to unit test)."""

from ..schemas import Entity


def decode_bio(
    text: str,
    offsets: list[tuple[int, int]],
    labels: list[str],
    scores: list[float],
) -> list[Entity]:
    """Merge token-level BIO tags into character-level entity spans.

    offsets: (start, end) char offsets per token; (0, 0) marks special tokens.
    labels:  tag per token, e.g. "B-DATE", "I-DATE", "O".
    """
    entities: list[Entity] = []
    cur: dict | None = None

    def flush():
        nonlocal cur
        if cur:
            entities.append(
                Entity(
                    label=cur["label"],
                    text=text[cur["start"] : cur["end"]],
                    start=cur["start"],
                    end=cur["end"],
                    score=sum(cur["scores"]) / len(cur["scores"]),
                )
            )
        cur = None

    for (s, e), tag, sc in zip(offsets, labels, scores):
        if s == e:  # special token
            continue
        if tag == "O":
            flush()
            continue
        prefix, _, name = tag.partition("-")
        if prefix == "B" or cur is None or cur["label"] != name:
            flush()
            cur = {"label": name, "start": s, "end": e, "scores": [sc]}
        else:  # I- continuing the same entity
            cur["end"] = e
            cur["scores"].append(sc)
    flush()
    return entities
