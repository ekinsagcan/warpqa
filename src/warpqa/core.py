"""Evaluate source-to-target homographies in normalized image coordinates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
FrameSize = tuple[int, int]
Point = tuple[float, float]
NORM_EPSILON = 1e-12
CORNERS: FloatArray = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)


@dataclass(frozen=True)
class Policy:
    """Thresholds for images in the original pixel coordinate systems."""

    max_error_px: float = 3.0
    min_inliers: int = 8
    min_inlier_ratio: float = 0.5
    min_coverage: float = 0.01
    min_overlap: float = 0.05
    max_canvas_area_ratio: float = 12.0
    allow_reflection: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.min_inliers, Integral)
            or isinstance(self.min_inliers, bool)
            or self.min_inliers < 4
        ):
            raise ValueError("min_inliers must be an integer of at least 4")
        for name in ("min_inlier_ratio", "min_coverage", "min_overlap"):
            _number(name, getattr(self, name), 0.0, 1.0)
        _number("max_error_px", self.max_error_px, math.nextafter(0, 1), math.inf)
        _number("max_canvas_area_ratio", self.max_canvas_area_ratio, 1.0, math.inf)
        if not isinstance(self.allow_reflection, bool):
            raise ValueError("allow_reflection must be a boolean")


@dataclass(frozen=True)
class Report:
    """Diagnostics and reason codes for a candidate transform."""

    accepted: bool
    reasons: tuple[str, ...]
    input_matches: int
    unique_matches: int
    inliers: int | None = None
    invalid_projections: int | None = None
    inlier_ratio: float | None = None
    source_coverage: float | None = None
    target_coverage: float | None = None
    forward_p95_px: float | None = None
    backward_p95_px: float | None = None
    projected_source_overlap: float | None = None
    target_overlap: float | None = None
    canvas_area_ratio: float | None = None
    reflected: bool | None = None


def _number(name: str, value: object, minimum: float, maximum: float) -> None:
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            numeric = float(value)
        except OverflowError:
            numeric = math.inf
        if math.isfinite(numeric) and minimum <= numeric <= maximum:
            return
    raise ValueError(f"{name} must be finite and between {minimum:g} and {maximum:g}")


def _size(size: FrameSize, name: str) -> FloatArray:
    if (
        not isinstance(size, (tuple, list))
        or len(size) != 2
        or any(
            not isinstance(axis, Integral) or isinstance(axis, bool) or not 1 <= axis < 2**31
            for axis in size
        )
    ):
        raise ValueError(f"{name} must contain two integer dimensions in [1, 2^31)")
    return np.asarray(size, dtype=np.float64)


def _array(value: ArrayLike, name: str) -> FloatArray:
    data = np.asarray(value)
    if data.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values")
    with np.errstate(over="ignore"):
        result = data.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return result


def _points(value: ArrayLike, size: FloatArray, name: str) -> FloatArray:
    points = _array(value, name)
    if points.shape == (0,):
        points = points.reshape(0, 2)
    if points.ndim == 3 and points.shape[1:] == (1, 2):
        points = points[:, 0, :]
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2) or (N, 1, 2)")
    if np.any(points < 0) or np.any(points >= size):
        raise ValueError(f"{name} must lie within its image")
    return points / size


def _homogeneous(matrix: FloatArray, points: FloatArray) -> tuple[FloatArray, FloatArray]:
    positions = np.column_stack((points, np.ones(len(points))))
    return positions @ matrix.T, np.abs(positions) @ np.abs(matrix[2])


def _project(matrix: FloatArray, points: FloatArray) -> tuple[FloatArray, NDArray[np.bool_]]:
    mapped, bound = _homogeneous(matrix, points)
    denominator = mapped[:, 2]
    valid = np.abs(denominator) > NORM_EPSILON * np.maximum(bound, 1)
    projected = np.zeros_like(mapped[:, :2])
    np.divide(mapped[:, :2], denominator[:, None], out=projected, where=valid[:, None])
    return projected, valid


def _signed_area(vertices: list[Point]) -> float:
    if len(vertices) < 3:
        return 0.0
    x0, y0 = vertices[0]
    return (
        math.fsum(
            (ax - x0) * (by - y0) - (ay - y0) * (bx - x0)
            for (ax, ay), (bx, by) in zip(vertices, vertices[1:] + vertices[:1], strict=True)
        )
        / 2
    )


def _clip(vertices: list[Point], axis: int, edge: float, sign: int) -> list[Point]:
    if not vertices:
        return []
    output: list[Point] = []
    previous = vertices[-1]
    previous_inside = sign * (previous[axis] - edge) >= 0
    for current in vertices:
        current_inside = sign * (current[axis] - edge) >= 0
        if current_inside != previous_inside:
            t = (edge - previous[axis]) / (current[axis] - previous[axis])
            other = 1 - axis
            other_value = previous[other] + t * (current[other] - previous[other])
            output.append((edge, other_value) if axis == 0 else (other_value, edge))
        if current_inside:
            output.append(current)
        previous, previous_inside = current, current_inside
    return output


def _coverage(points: FloatArray) -> float:
    ordered = [(float(x), float(y)) for x, y in np.unique(points, axis=0)]

    def half_hull(sequence: list[Point]) -> list[Point]:
        hull: list[Point] = []
        for point in sequence:
            while len(hull) >= 2:
                (ax, ay), (bx, by) = hull[-2:]
                cross = (bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax)
                if cross > 0:
                    break
                hull.pop()
            hull.append(point)
        return hull

    return abs(_signed_area(half_hull(ordered)[:-1] + half_hull(ordered[::-1])[:-1]))


def assess(
    homography: ArrayLike,
    source_size: FrameSize,
    target_size: FrameSize,
    source_points: ArrayLike,
    target_points: ArrayLike,
    policy: Policy | None = None,
) -> Report:
    """Score paired pixel points and a 3x3 matrix mapping source pixels to target pixels.

    Invalid input raises ValueError. A well-formed but singular matrix or one
    whose projective horizon crosses the source frame yields a rejected Report.
    A validation set not used to fit the matrix gives stronger evidence.
    """
    rules = Policy() if policy is None else policy
    source_scale, target_scale = (
        _size(source_size, "source_size"),
        _size(target_size, "target_size"),
    )
    source = _points(source_points, source_scale, "source_points")
    target = _points(target_points, target_scale, "target_points")
    if len(source) != len(target):
        raise ValueError("source_points and target_points must have the same length")
    input_matches = len(source)
    pairs = np.unique(np.column_stack((source, target)), axis=0)
    source, target = pairs[:, :2], pairs[:, 2:]
    unique_matches = len(pairs)

    matrix = _array(homography, "homography")
    if matrix.shape != (3, 3):
        raise ValueError("homography must have shape (3, 3)")
    scale = float(np.max(np.abs(matrix)))
    if scale == 0:
        return Report(False, ("singular_homography",), input_matches, unique_matches)
    source_units = np.append(source_scale, 1)
    target_units = np.append(target_scale, 1)
    matrix = (matrix / scale) * source_units / target_units[:, None]
    matrix /= np.max(np.abs(matrix))
    if np.linalg.cond(matrix) >= 1 / NORM_EPSILON:
        return Report(False, ("singular_homography",), input_matches, unique_matches)

    mapped, bound = _homogeneous(matrix, CORNERS)
    w = mapped[:, 2]
    epsilon = NORM_EPSILON * np.maximum(bound, 1)
    if not (np.all(w > epsilon) or np.all(w < -epsilon)):
        return Report(False, ("projective_horizon",), input_matches, unique_matches)
    corners = mapped[:, :2] / w[:, None]
    vertices = [(float(x), float(y)) for x, y in corners]
    area = _signed_area(vertices)
    if area == 0:
        return Report(False, ("degenerate_projection",), input_matches, unique_matches)

    clipped = vertices
    for axis, edge, sign in ((0, 0.0, 1), (0, 1.0, -1), (1, 0.0, 1), (1, 1.0, -1)):
        clipped = _clip(clipped, axis, edge, sign)
    intersection = abs(_signed_area(clipped))
    target_overlap = min(intersection, 1.0)
    projected_source_overlap = min(intersection / abs(area), 1.0)
    canvas_span = np.maximum(corners.max(axis=0), 1) - np.minimum(corners.min(axis=0), 0)
    canvas_area_ratio = float(np.prod(canvas_span))

    forward, forward_valid = _project(matrix, source)
    inverse = np.linalg.inv(matrix)
    inverse /= np.max(np.abs(inverse))
    backward, backward_valid = _project(inverse, target)
    valid = forward_valid & backward_valid
    forward_delta = (forward - target) * target_scale
    backward_delta = (backward - source) * source_scale
    forward_error = np.hypot(forward_delta[:, 0], forward_delta[:, 1])
    backward_error = np.hypot(backward_delta[:, 0], backward_delta[:, 1])
    inlier = valid & (forward_error <= rules.max_error_px) & (backward_error <= rules.max_error_px)
    inliers = int(np.count_nonzero(inlier))
    invalid_projections = unique_matches - int(np.count_nonzero(valid))
    ratio = inliers / unique_matches if unique_matches else 0.0
    source_coverage, target_coverage = _coverage(source[inlier]), _coverage(target[inlier])

    checks = (
        (area < 0 and not rules.allow_reflection, "reflected_projection"),
        (intersection == 0, "disjoint_frames"),
        (
            0 < min(projected_source_overlap, target_overlap) < rules.min_overlap,
            "low_frame_overlap",
        ),
        (canvas_area_ratio > rules.max_canvas_area_ratio, "oversized_canvas"),
        (inliers < rules.min_inliers, "too_few_inliers"),
        (ratio < rules.min_inlier_ratio, "low_inlier_ratio"),
        (
            inliers >= 4 and min(source_coverage, target_coverage) <= NORM_EPSILON,
            "collinear_inliers",
        ),
        (
            NORM_EPSILON < min(source_coverage, target_coverage) < rules.min_coverage,
            "low_inlier_coverage",
        ),
    )
    reasons = tuple(code for failed, code in checks if failed)
    return Report(
        accepted=not reasons,
        reasons=reasons,
        input_matches=input_matches,
        unique_matches=unique_matches,
        inliers=inliers,
        invalid_projections=invalid_projections,
        inlier_ratio=ratio,
        source_coverage=source_coverage,
        target_coverage=target_coverage,
        forward_p95_px=float(np.percentile(forward_error[valid], 95)) if valid.any() else None,
        backward_p95_px=float(np.percentile(backward_error[valid], 95)) if valid.any() else None,
        projected_source_overlap=projected_source_overlap,
        target_overlap=target_overlap,
        canvas_area_ratio=canvas_area_ratio,
        reflected=area < 0,
    )
