"""Direct evaluation should score each matched pair at most once."""

import pytest

from vigitwin.eval import evaluate


@pytest.mark.parametrize("second", ["duplicates", "unrelated", "abstain"])
def test_duplicate_annotation_cannot_override_ground_truth(second):
    annotations = [
        {"pair_id": "A__B", "duplicates_assessment": label}
        for label in ("duplicates", second)
    ]
    with pytest.raises(ValueError, match="duplicate pair_id 'A__B' in eval_annotations"):
        evaluate([{"pair_id": "A__B", "final_label": "Duplicates"}], annotations)


@pytest.mark.parametrize("second", ["Unrelated", "Duplicates", "Abstain"])
def test_repeated_prediction_cannot_reweight_precision(second):
    results = [
        {"pair_id": "A__B", "final_label": "Unrelated"},
        {"pair_id": "C__D", "final_label": "Unrelated"},
    ]
    annotations = [
        {"pair_id": "A__B", "duplicates_assessment": "unrelated"},
        {"pair_id": "C__D", "duplicates_assessment": "duplicates"},
    ]
    assert evaluate(results, annotations).nonduplicates_vs_duplicates.precision == 0.5
    results.append({"pair_id": "A__B", "final_label": second})
    with pytest.raises(ValueError, match="duplicate pair_id 'A__B' in pipeline_results"):
        evaluate(results, annotations)


def test_abstaining_first_prediction_still_counts_as_a_match():
    results = [{"pair_id": "A__B", "final_label": "Abstain"}]
    annotations = [{"pair_id": "A__B", "duplicates_assessment": "duplicates"}]
    with pytest.raises(ValueError, match="pipeline_results"):
        evaluate(results * 2, annotations)


def test_repeated_unmatched_predictions_are_still_ignored():
    results = [{"pair_id": "A__B", "final_label": "Unrelated"}]
    assert evaluate(results * 2, []).n_pairs == 0


def test_repeated_prediction_cannot_double_count_annotation_abstains():
    results = [{"pair_id": "A__B", "final_label": "Duplicates"}]
    annotations = [{"pair_id": "A__B", "duplicates_assessment": "abstain"}]
    with pytest.raises(ValueError, match="pipeline_results"):
        evaluate(results * 2, annotations)
