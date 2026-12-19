# WarpQA

WarpQA checks a proposed homography before an image registration or panorama
pipeline warps images or allocates a canvas. A high matcher inlier count can
come from correspondences clustered in one corner or spread along one line.
The resulting transform can still have very little frame overlap, or project
the source horizon through the canvas.

Supply a 3×3 source-to-target transform and the matched point coordinates.
WarpQA returns a report with residuals in both directions, spatial inlier coverage,
overlap and canvas area. It works with OpenCV arrays and requires only NumPy.

## Install from source

Requires Python 3.10 or later.

```bash
python -m pip install .
warpqa examples/translation.json
```

The example translates a 100 × 100 image by (20, 10) pixels. It reports 9
inliers, 72% overlap on both frames, and a canvas area 1.32 times the target area.

## Python API

```python
import numpy as np
from warpqa import Policy, assess

source = np.array([(x, y) for x in (10, 40, 70) for y in (10, 45, 80)])
target = source + [20, 10]
source_to_target = [[1, 0, 20], [0, 1, 10], [0, 0, 1]]

report = assess(source_to_target, (100, 100), (100, 100), source, target, Policy(max_error_px=2.0))
if report.accepted:
    print(report.target_overlap)
else:
    print(report.reasons)
```

Use sizes in `(width, height)` order and matched coordinates in `(x, y)`
order. Points must fall inside their respective images. WarpQA supports
`(N, 2)` and OpenCV-style `(N, 1, 2)` point arrays. The matrix must map
coordinates at the same resolution as the input points.

### OpenCV integration

When possible, keep a separate set of correspondences to evaluate the fit.
Fit on the training matches, then pass the validation matches, including
any outliers, to WarpQA. A mask from RANSAC filters training inliers and
cannot measure the validation inlier ratio.

```python
import cv2
from warpqa import assess

matrix, _ = cv2.findHomography(training_source, training_target, cv2.RANSAC, 3.0)
if matrix is None:
    raise ValueError("homography estimation failed")
report = assess(
    matrix,
    source_image.shape[1::-1],
    target_image.shape[1::-1],
    validation_source,
    validation_target,
)
```

Run the [reproducible validation example](examples/opencv_validation.py) with
`python -m pip install opencv-python-headless` and
`python examples/opencv_validation.py`. The synthetic validation split includes
outliers that were never used in fitting.

### Real image pair

The [SIFT example](examples/sift_image_pair.py) runs on two local images. It
keeps feature locations distinct and separates the fit and validation sets.
Run it on `box.png` and `box_in_scene.png` from the linked OpenCV revision:

```bash
python examples/sift_image_pair.py /path/to/box.png /path/to/box_in_scene.png
```

With OpenCV 5.1.0, WarpQA accepted the fitted homography with 24 inliers
among 26 held-out pairs. The identity matrix produced zero inliers and
was rejected. The percentile fields include the outlying pairs. See the
[recorded report](examples/sift_image_pair.result.json) for all metrics.
[OpenCV sample files](https://github.com/opencv/opencv/tree/0f7cf6c7d5c0fec362b233485e771f04cb86e280/samples/data)

## CLI

Pass a UTF-8 JSON filename, or use `warpqa -` to read JSON from standard input.
See [translation.json](examples/translation.json) for the input shape. The
optional `policy` object accepts the keyword arguments in the table below.
Every valid input produces a single JSON object with `schema_version` set to 1.
Metrics that could not be calculated are `null`.

| Exit code | Meaning |
| --- | --- |
| 0 | All geometry and match checks passed |
| 1 | Candidate rejected. Read `reasons` in the JSON report |
| 2 | Invalid input or file error. Read stderr |

Single-input mode reads at most 16 MiB. Both modes read only the supplied
input path or stdin, emit reports to stdout, and make no network calls.

### Batch evaluation

Pass `--jsonl` to evaluate a newline-delimited file or stdin. Each nonblank
line uses the same JSON object as single-input mode. WarpQA emits one report
per candidate in order, with a 1-based `line_number` back to the original input.
The 16 MiB limit applies to each input record, excluding the line ending.

```bash
warpqa --jsonl candidates.jsonl > reports.jsonl
```

Rejections still produce a report and do not interrupt the batch. Exit code `0`
means all candidates passed (including an empty batch), `1` means at least one
was rejected, and `2` means an input or file error interrupted the batch. A
malformed record is reported on stderr with its line number. Reports already
written before the error remain available in the output.

For example, DuckDB can summarize completed reports directly:

```sql
SELECT accepted, count(*) AS candidates
FROM read_ndjson_auto('reports.jsonl')
GROUP BY accepted;
```

## Interpreting results

The matrix is normalized in frame coordinates before testing its conditioning
and assessing the homography's denominator at the four source corners. If the
denominator crosses or approaches zero on the source frame, the report returns
`projective_horizon`. If the matrix is effectively singular, the reason is
`singular_homography`.

WarpQA clips the projected source polygon to the target rectangle. The same
intersection area divided by the target area or the projected source area gives
`target_overlap` or `projected_source_overlap`, respectively. The axis-aligned
bounding rectangle of both frames gives `canvas_area_ratio`, relative to the
target area. A canvas allocation still needs its own absolute pixel or byte limit.

A match counts as an inlier only if its forward and backward Euclidean errors
are each within the pixel threshold. The percentile fields use all unique pairs
with a finite projection in both directions, including outliers. Exact duplicate
pairs contribute only once. Coverage is the area of each inlier convex hull
divided by its own frame area. Collinear inliers can cause rejection even with
perfect residuals.

| Policy argument | Default | Meaning |
| --- | ---: | --- |
| `max_error_px` | 3.0 | Maximum error in each direction |
| `min_inliers` | 8 | Required number of inliers |
| `min_inlier_ratio` | 0.50 | Inliers divided by all unique pairs |
| `min_coverage` | 0.01 | Minimum inlier hull share of each frame |
| `min_overlap` | 0.05 | Minimum intersection share of each frame in target coordinates |
| `max_canvas_area_ratio` | 12.0 | Maximum canvas area relative to target area |
| `allow_reflection` | false | Allow a transform that reverses orientation |

The defaults are starting points. Narrow overlaps and extreme perspective may
need different thresholds. Geometry alone cannot validate a seam, identify
parallax, or catch every plausible false match on a repeated texture. WarpQA
expects a planar or projective pairwise model and does not stitch or blend images.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest --cov=warpqa --cov-report=term-missing
python -m ruff check .
python -m mypy
python -m build
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for test fixtures and bug reports.
Licensed under [Apache-2.0](LICENSE).
