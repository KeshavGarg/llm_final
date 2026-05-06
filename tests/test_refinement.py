from hybrid_refine.refinement import positions_overlapping_spans, reconstruct_sparse_text


def test_positions_overlapping_spans_skips_special_offsets():
    offsets = [(0, 0), (0, 3), (3, 5), (6, 9), (0, 0)]
    assert positions_overlapping_spans(offsets, [(2, 7)]) == [1, 2, 3]


def test_positions_overlapping_spans_empty_when_no_overlap():
    offsets = [(0, 0), (0, 3), (4, 8)]
    assert positions_overlapping_spans(offsets, [(9, 12)]) == []


def test_reconstruct_sparse_text_preserves_unmasked_text():
    class ToyTokenizer:
        def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=True):
            return "".join({101: "XX", 102: "YY"}[idx] for idx in ids)

    text = "abc def ghi"
    rebuilt = reconstruct_sparse_text(
        text=text,
        spans=[(4, 7)],
        offset_mapping=[(0, 3), (4, 7), (8, 11)],
        input_ids=[100, 101, 102],
        tokenizer=ToyTokenizer(),
    )
    assert rebuilt == "abc XX ghi"
