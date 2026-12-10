import importlib
import json
from pathlib import Path

import pytest

from sonakit.capabilities.image_minor_detection.models import MinorDetectionResponse

BOX = (10, 10, 80, 80)


@pytest.fixture
def evaluator(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("evaluate_age")


def person(identity, age, box=BOX):
    return {"identity": identity, "age": age, "box": box}


def example(evaluator, image, split, people, **groups):
    return evaluator.Example(image=image, split=split, people=people, groups=groups)


def response(suspected, boxes=(), *, evaluated=True):
    return MinorDetectionResponse(
        width=400,
        height=300,
        has_suspected_minor=suspected,
        age_threshold=18,
        evaluated_person_count=len(boxes) if evaluated else 0,
        skipped_person_count=0 if evaluated else len(boxes),
        model_version="model",
        policy_version="policy",
        persons=[
            {
                "face_box": box,
                "body_box": None,
                "face_score": 0.91,
                "body_score": None,
                "estimated_age": 20 if evaluated else None,
                "inference_mode": "face_only" if evaluated else None,
                "skip_reason": None if evaluated else "no_usable_crop",
            }
            for box in boxes
        ],
    )


def manifest_path(tmp_path, rows):
    path = tmp_path / "inputs.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return path


def test_manifest_rejects_identity_overlap_with_a_crowded_holdout(tmp_path, evaluator):
    path = manifest_path(
        tmp_path,
        [
            {"image": "one.jpg", "split": "calibration", "people": [person("a", 17)]},
            {
                "image": "two.jpg",
                "split": "holdout",
                "people": [person("b", 27), person("a", 17, None)],
            },
        ],
    )
    (tmp_path / "one.jpg").write_bytes(b"one")
    (tmp_path / "two.jpg").write_bytes(b"two")
    with pytest.raises(ValueError, match="both calibration and holdout"):
        evaluator.read_manifest(path)


def test_manifest_fingerprint_tracks_image_and_rejects_duplicate_bytes(tmp_path, evaluator):
    path = manifest_path(
        tmp_path,
        [
            {"image": "one.jpg", "split": "calibration", "people": [person("a", 17)]},
            {"image": "two.jpg", "split": "holdout", "people": [person("b", 27)]},
        ],
    )
    (tmp_path / "one.jpg").write_bytes(b"one")
    second = tmp_path / "two.jpg"
    second.write_bytes(b"two")
    rows, fingerprint = evaluator.read_manifest(path)
    assert rows[1].image == second
    second.write_bytes(b"updated")
    assert evaluator.read_manifest(path)[1] != fingerprint
    second.write_bytes(b"one")
    with pytest.raises(ValueError, match="duplicate image bytes"):
        evaluator.read_manifest(path)


def test_match_maximizes_one_to_one_recall_and_counts_duplicates(evaluator):
    truth = [(0, 0, 10, 10), (4, 0, 10, 10)]
    predictions = [(2, 0, 10, 10), (0, 0, 10, 10), (0, 0, 9, 10)]
    matches, duplicates = evaluator.match_faces(truth, predictions)
    assert matches == {0: 1, 1: 0}
    assert duplicates == 1


def test_report_includes_missed_minors_and_keeps_errors_in_denominator(evaluator):
    minor_box = (200, 200, 30, 30)
    rows = [
        example(
            evaluator,
            "mixed.jpg",
            "holdout",
            [person("a", 30), person("b", 17, minor_box)],
            device="ios",
        ),
        example(
            evaluator,
            "hidden.jpg",
            "holdout",
            [person("c", 40), person("a", 30), person("d", 16, None)],
        ),
        example(evaluator, "adult.jpg", "holdout", [person("e", 20)], device="android"),
        example(evaluator, "broken.jpg", "holdout", [person("f", 19)], device="ios"),
        example(evaluator, "age-unavailable.jpg", "holdout", [person("g", None)]),
    ]
    clusters = evaluator.identity_clusters(rows)
    assert clusters[0] == clusters[1]
    assert len(set(clusters)) == 4
    outcomes = [
        evaluator.Outcome(rows[0], clusters[0], 200, response(False, (BOX, BOX))),
        evaluator.Outcome(rows[1], clusters[1], 190, response(False, (BOX,))),
        evaluator.Outcome(rows[2], clusters[2], 140, response(True, (BOX,))),
        evaluator.Outcome(rows[3], clusters[3], 20, error="invalid_image"),
        evaluator.Outcome(rows[4], clusters[4], 40, error="age_inference_failed"),
    ]
    report = evaluator.make_report(outcomes)
    overall = report["overall"]
    assert overall["underage_false_pass"]["fraction"] == 1
    assert overall["underage_false_pass"]["identity_components"] == 1
    assert overall["adult_false_block"]["fraction"] == 0.5
    assert overall["adult_not_cleared"]["fraction"] == 1
    assert overall["request_failure"]["fraction"] == 0.4
    assert overall["screening_completed"]["fraction"] == 0.6
    assert overall["ground_truth_age_unavailable_images"] == 1
    assert overall["errors"] == {"invalid_image": 1, "age_inference_failed": 1}
    assert report["groups"]["device"]["ios"]["request_failure"]["fraction"] == 0.5
    assert report["local_processing_ms_p95"] == 200

    detection = report["detection"]
    assert detection["underage_false_pass_with_unmatched_minor_images"] == 2
    assert detection["duplicate_boxes"] == 1
    assert detection["recall_by_face_short_edge_px"]["<32"]["fraction"] == 0
    assert detection["matched_center_error_px_p95"] == 0
    assert detection["matched_mean_iou"] == 1


def test_rate_uses_independent_identity_components_for_uncertainty(evaluator):
    clustered = evaluator.rate((0, False) for _ in range(20))
    independent = evaluator.rate((index, False) for index in range(20))
    assert clustered["fraction"] == independent["fraction"] == 0
    assert clustered["ci95"][1] > independent["ci95"][1] > 0
    assert evaluator.rate([])["ci95"] is None


def test_evaluation_reports_condition_specific_recall_and_unestimated_faces(evaluator):
    dim = {**person("a", None), "conditions": {"lighting": "low", "occlusion": "clear"}}
    hidden = {**person("b", None), "conditions": {"lighting": "low", "occlusion": "partial"}}
    outcomes = [
        evaluator.Outcome(
            example(evaluator, "dim.jpg", "holdout", [dim]),
            0,
            130,
            result=response(False, (BOX,), evaluated=False),
        ),
        evaluator.Outcome(
            example(evaluator, "occluded.jpg", "holdout", [hidden]),
            1,
            130,
            error="age_unavailable",
        ),
    ]
    report = evaluator.make_report(outcomes)
    detection = report["detection"]
    dim_metrics = detection["by_face_condition"]["lighting"]["low"]
    assert dim_metrics["recall"]["events"] == 1
    assert dim_metrics["recall"]["total"] == 2
    assert dim_metrics["no_age_estimate_among_matched"]["fraction"] == 1
    assert dim_metrics["matched_center_error_px_p95"] == 0
    occluded = detection["by_face_condition"]["occlusion"]["partial"]
    assert occluded["recall"]["fraction"] == 0
    assert occluded["no_age_estimate_among_matched"]["total"] == 0
    assert occluded["matched_mean_iou"] is None
    assert detection["recall_by_face_short_edge_px"]["64-95"]["fraction"] == 0.5
    assert (
        detection["matched_faces_by_short_edge_px"]["64-95"]["no_age_estimate_among_matched"][
            "fraction"
        ]
        == 1
    )


def test_holdout_checks_dataset_and_evaluation_contract(tmp_path, evaluator):
    contract = evaluator.evaluation_contract(evaluator.AgePolicy())
    digest = evaluator.canonical_sha256(contract)
    assert evaluator.canonical_sha256(evaluator.MANIFEST) == contract["model_manifest_sha256"]
    report = tmp_path / "calibration.json"
    report.write_text(
        json.dumps(
            {
                "split": "calibration",
                "dataset_sha256": "dataset",
                "evaluation_contract": contract,
                "evaluation_contract_sha256": digest,
            }
        )
    )
    evaluator.verify_calibration_report(report, "dataset", digest)
    with pytest.raises(ValueError, match="dataset differs"):
        evaluator.verify_calibration_report(report, "changed", digest)
    with pytest.raises(ValueError, match="model, policy, budgets, or metrics differ"):
        evaluator.verify_calibration_report(report, "dataset", "changed")


def test_zero_evaluated_is_reported_separately_from_http_errors(evaluator):
    image = example(evaluator, "adult.jpg", "holdout", [person("adult", 30)])
    result = response(False, (BOX,), evaluated=False)
    metrics = evaluator.risk_metrics([evaluator.Outcome(image, 0, 10, result=result)])
    assert metrics["zero_evaluated_person"]["events"] == 1
    assert metrics["request_failure"]["events"] == 0
    assert metrics["adult_false_block"]["events"] == 0
    assert metrics["adult_not_cleared"]["events"] == 0
    assert metrics["screening_completed"]["events"] == 1
    assert metrics["errors"] == {}


def test_evaluation_uses_the_deployed_age_boundary(evaluator, monkeypatch):
    monkeypatch.setattr(evaluator.get_settings(), "minor_age_threshold", 15)
    older = example(evaluator, "older.jpg", "holdout", [person("older", 17)])
    younger = example(evaluator, "younger.jpg", "holdout", [person("younger", 14)])
    assert not evaluator.Outcome(older, 0, 1).has_minor
    assert evaluator.Outcome(younger, 1, 1).has_minor
    contract = evaluator.evaluation_contract(evaluator.AgePolicy())
    assert contract["screening_age_threshold"] == contract["metrics"]["risk_age"] == 15
