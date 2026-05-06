from hybrid_refine.metrics import summarize_metric_rows


def test_summarize_metric_rows_averages_numeric_values():
    summary = summarize_metric_rows(
        [
            {"draft_ppl": 10.0, "masked_tokens": 2, "name": "a"},
            {"draft_ppl": 14.0, "masked_tokens": 4, "name": "b"},
        ]
    )
    assert summary == {"mean_draft_ppl": 12.0, "mean_masked_tokens": 3.0}
