"""Fit a homography on real SIFT matches and check it on held-out correspondences."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import cv2
import numpy as np

from warpqa import assess


def validate_pair(source_path: str, target_path: str) -> dict[str, object]:
    source = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)
    target = cv2.imread(target_path, cv2.IMREAD_GRAYSCALE)
    if source is None or target is None:
        raise ValueError("could not load both input images")
    cv2.setNumThreads(1)
    sift = cv2.SIFT_create()
    source_keys, source_features = sift.detectAndCompute(source, None)
    target_keys, target_features = sift.detectAndCompute(target, None)
    if source_features is None or target_features is None or len(target_features) < 2:
        raise ValueError("the pair does not contain enough SIFT features")

    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(source_features, target_features, k=2)
    good = [first for first, second in pairs if first.distance < 0.75 * second.distance]
    # SIFT may use several orientations at the same location. Keep locations
    # unique on both sides before separating fitting and validation matches.
    a_points = set()
    b_points = set()
    matches = []
    for match in sorted(good, key=lambda match: (match.distance, match.queryIdx, match.trainIdx)):
        left, right = source_keys[match.queryIdx].pt, target_keys[match.trainIdx].pt
        if left in a_points or right in b_points:
            continue
        a_points.add(left)
        b_points.add(right)
        matches.append((left, right))
    if len(matches) < 20:
        raise ValueError(f"need at least 20 unique ratio-filtered matches, found {len(matches)}")
    a, b = np.asarray(matches, dtype=np.float64).transpose(1, 0, 2)

    rng = np.random.default_rng(42)
    shuffled = rng.permutation(len(a))
    split = len(shuffled) * 3 // 5
    used, held = shuffled[:split], shuffled[split:]
    cv2.setRNGSeed(42)
    matrix, mask = cv2.findHomography(a[used], b[used], cv2.RANSAC, 3.0)
    if matrix is None:
        raise ValueError("OpenCV could not fit a homography")
    fitted = assess(matrix, source.shape[1::-1], target.shape[1::-1], a[held], b[held])
    identity = assess(np.eye(3), source.shape[1::-1], target.shape[1::-1], a[held], b[held])
    return {
        "opencv": cv2.__version__,
        "match_count": len(matches),
        "training_count": len(used),
        "training_inliers": int(np.count_nonzero(mask)),
        "fitted": asdict(fitted),
        "identity_control": asdict(identity),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("target")
    args = parser.parse_args()
    try:
        result = validate_pair(args.source, args.target)
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
