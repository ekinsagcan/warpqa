from dataclasses import replace

import numpy as np
import pytest

from warpqa import Policy, assess

FRAME = (100, 100)
GRID = np.array([(x, y) for x in (10, 40, 70) for y in (10, 45, 80)])
IDENTITY = np.eye(3)


def test_identity_with_opencv_point_shape():
    result = assess(IDENTITY, FRAME, FRAME, GRID[:, None, :], GRID)
    assert result.accepted
    assert result.inliers == 9
    assert result.inlier_ratio == 1
    assert result.source_coverage == pytest.approx(0.42)
    assert result.target_coverage == pytest.approx(0.42)
    assert result.target_overlap == pytest.approx(1)
    assert result.canvas_area_ratio == pytest.approx(1)
    assert result.forward_p95_px == pytest.approx(0)
    assert result.backward_p95_px == pytest.approx(0)


def test_translation_reports_intersection_and_canvas():
    matrix = [[1, 0, 20], [0, 1, 10], [0, 0, 1]]
    result = assess(matrix, FRAME, FRAME, GRID, GRID + [20, 10])
    assert result.accepted
    assert result.target_overlap == pytest.approx(0.72)
    assert result.projected_source_overlap == pytest.approx(0.72)
    assert result.canvas_area_ratio == pytest.approx(1.32)


def test_different_image_resolutions_use_their_own_pixel_units():
    target = GRID * [2, 0.5]
    result = assess(np.diag([2, 0.5, 1]), FRAME, (200, 50), GRID, target)
    assert result.accepted
    assert result.projected_source_overlap == pytest.approx(1)
    assert result.target_coverage == pytest.approx(result.source_coverage)


def test_candidate_checks_both_forward_and_backward_error():
    source = GRID * 2
    target = GRID + [2, 0]
    result = assess(np.diag([0.5, 0.5, 1]), (200, 200), FRAME, source, target)
    assert result.forward_p95_px == pytest.approx(2)
    assert result.backward_p95_px == pytest.approx(4)
    assert result.inliers == 0
    assert "too_few_inliers" in result.reasons


def test_reports_quantiles_over_valid_pairs_including_outliers():
    target = GRID.copy()
    target[-1] += [15, 0]
    result = assess(IDENTITY, FRAME, FRAME, GRID, target)
    assert result.accepted
    assert result.inliers == 8
    assert result.inlier_ratio == pytest.approx(8 / 9)
    assert result.forward_p95_px == pytest.approx(9)


def test_duplicates_do_not_inflate_support():
    source = np.tile(GRID[:3], (8, 1))
    result = assess(IDENTITY, FRAME, FRAME, source, source)
    assert result.input_matches == 24
    assert result.unique_matches == 3
    assert result.inliers == 3
    assert "too_few_inliers" in result.reasons


@pytest.mark.parametrize(
    ("points", "reason"),
    [
        (np.column_stack((np.arange(10), np.arange(10) * 2)), "collinear_inliers"),
        (GRID / 100, "low_inlier_coverage"),
    ],
)
def test_perfect_residuals_can_still_have_bad_spatial_support(points, reason):
    result = assess(IDENTITY, FRAME, FRAME, points, points)
    assert result.inlier_ratio == 1
    assert result.forward_p95_px == pytest.approx(0)
    assert reason in result.reasons


@pytest.mark.parametrize(
    ("matrix", "reason"),
    [
        (np.zeros((3, 3)), "singular_homography"),
        (np.diag([1, 1, 0]), "singular_homography"),
        ([[1, 0, 0], [0, 1, 0], [1, 0, -50]], "projective_horizon"),
        ([[1, 0, 0], [0, 1, 0], [1, 0, 1e-14]], "singular_homography"),
        ([[1, 0, 10], [0, 1, 0], [1, 0, 1e-14]], "projective_horizon"),
        ([[1, 0, 101], [0, 1, 0], [0, 0, 1]], "disjoint_frames"),
        ([[1, 0, 97], [0, 1, 0], [0, 0, 1]], "low_frame_overlap"),
        (np.diag([4, 4, 1]), "oversized_canvas"),
    ],
)
def test_rejects_bad_frame_geometry(matrix, reason):
    result = assess(matrix, FRAME, FRAME, GRID, GRID)
    assert not result.accepted
    assert reason in result.reasons


def test_reflection_requires_explicit_opt_in():
    reflected = [[-1, 0, 100], [0, 1, 0], [0, 0, 1]]
    target = np.column_stack((100 - GRID[:, 0], GRID[:, 1]))
    rejected = assess(reflected, FRAME, FRAME, GRID, target)
    accepted = assess(reflected, FRAME, FRAME, GRID, target, Policy(allow_reflection=True))
    assert rejected.reasons == ("reflected_projection",)
    assert rejected.reflected and accepted.reflected
    assert accepted.accepted


def test_projective_quadrilateral_overlap_uses_polygon_area():
    matrix = np.array([[1, 0, 0], [0, 1, 0], [0.005, 0, 1]])
    raw = np.column_stack((GRID, np.ones(len(GRID)))) @ matrix.T
    result = assess(matrix, FRAME, FRAME, GRID, raw[:, :2] / raw[:, 2:])
    assert result.accepted
    assert result.target_overlap == pytest.approx(5 / 9)
    assert result.projected_source_overlap == pytest.approx(1)


def test_an_inverse_horizon_can_cross_uncovered_target_pixels():
    matrix = [[1, 0, 0], [0, 1, 0], [0.02, 0, 1]]
    result = assess(matrix, FRAME, FRAME, [[10, 10]], [[50, 20]])
    assert result.invalid_projections == 1
    assert result.forward_p95_px is None
    assert result.backward_p95_px is None


@pytest.mark.parametrize("scale", [1e-180, -1e-100, 1e180, -1e150])
def test_matrix_scale_does_not_change_results(scale):
    matrix = np.array([[1, 0, 10], [0, 1, 2], [0.002, 0, 1]])
    raw = np.column_stack((GRID, np.ones(len(GRID)))) @ matrix.T
    target = raw[:, :2] / raw[:, 2:]
    result = assess(matrix, FRAME, FRAME, GRID, target)
    scaled = assess(matrix * scale, FRAME, FRAME, GRID, target)
    assert result.accepted == scaled.accepted
    assert result.reasons == scaled.reasons
    assert result.forward_p95_px == pytest.approx(scaled.forward_p95_px, abs=1e-12)
    assert result.target_overlap == pytest.approx(scaled.target_overlap)
    assert result.canvas_area_ratio == pytest.approx(scaled.canvas_area_ratio)


def test_empty_evidence_produces_a_rejection_with_geometry():
    result = assess(IDENTITY, FRAME, FRAME, [], [])
    assert not result.accepted
    assert result.unique_matches == 0
    assert result.target_overlap == 1
    assert result.forward_p95_px is None


@pytest.mark.parametrize(
    ("index", "value", "message"),
    [
        (0, [[1]], "shape"),
        (0, np.full((3, 3), np.nan), "finite"),
        (0, np.full((3, 3), "1"), "numeric"),
        (1, (100.5, 100), "integer"),
        (2, (0, 100), "integer"),
        (3, [[1, 2, 3]], "shape"),
        (3, [[100, 1]], "within"),
        (4, [[1, 2]], "same length"),
    ],
)
def test_malformed_inputs_raise(index, value, message):
    args = [IDENTITY, FRAME, FRAME, GRID, GRID]
    args[index] = value
    with pytest.raises(ValueError, match=message):
        assess(*args)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_error_px", 0),
        ("max_error_px", float("inf")),
        ("min_inlier_ratio", 1.01),
        ("min_coverage", -0.5),
        ("min_overlap", True),
        ("min_inliers", 3),
        ("min_inliers", 4.5),
        ("max_canvas_area_ratio", 0.99),
        ("allow_reflection", 1),
    ],
)
def test_policy_validation(field, value):
    with pytest.raises(ValueError, match=field):
        replace(Policy(), **{field: value})
