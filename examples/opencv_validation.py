"""Fit on one set of OpenCV matches and report on a separate validation set."""

import json
from dataclasses import asdict

import cv2
import numpy as np

from warpqa import assess


def main() -> None:
    source = np.array(
        [(x, y) for x in range(10, 85, 5) for y in range(10, 85, 5)], dtype=np.float32
    )
    target = source + [11, 5]
    train = np.arange(len(source)) % 3 != 0

    training_target = target[train].copy()
    training_target[:4] += [1, 15]
    cv2.setRNGSeed(711)
    matrix, mask = cv2.findHomography(source[train], training_target, cv2.RANSAC, 2.0)
    if matrix is None:
        raise RuntimeError("OpenCV did not fit a homography")

    validation_target = target[~train].copy()
    validation_target[:10] += [0, 6]
    result = assess(matrix, (100, 100), (100, 100), source[~train, None, :], validation_target)
    print(json.dumps({"training_inliers": int(mask.sum()), **asdict(result)}, indent=2))
    if not result.accepted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
