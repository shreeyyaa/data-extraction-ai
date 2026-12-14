from data_extraction_ai.models.decoding import decode_bio

TEXT = "Total due 500 USD"
OFFSETS = [(0, 0), (0, 5), (6, 9), (10, 13), (14, 17), (0, 0)]  # [CLS] Total due 500 USD [SEP]


def test_merges_b_i_tags():
    labels = ["O", "O", "O", "B-AMOUNT", "I-AMOUNT", "O"]
    ents = decode_bio(TEXT, OFFSETS, labels, [1, 1, 1, 0.8, 0.6, 1])
    assert len(ents) == 1
    e = ents[0]
    assert (e.label, e.text, e.start, e.end) == ("AMOUNT", "500 USD", 10, 17)
    assert abs(e.score - 0.7) < 1e-9


def test_separate_entities_and_special_tokens_ignored():
    labels = ["B-X", "B-DOC", "O", "B-AMOUNT", "B-CUR", "B-X"]
    ents = decode_bio(TEXT, OFFSETS, labels, [1.0] * 6)
    assert [e.label for e in ents] == ["DOC", "AMOUNT", "CUR"]


def test_no_entities():
    assert decode_bio(TEXT, OFFSETS, ["O"] * 6, [1.0] * 6) == []
