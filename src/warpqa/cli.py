"""JSON interface for the warpqa geometry checks."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO

from .core import Policy, Report, assess

MAX_INPUT_BYTES = 16 * 1024**2
REQUIRED_FIELDS = {
    "homography",
    "source_size",
    "target_size",
    "source_points",
    "target_points",
}


def _evaluate(stream: BinaryIO) -> Report:
    raw = stream.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("input exceeds 16 MiB")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("input must be a JSON object")
    missing, extra = REQUIRED_FIELDS - data.keys(), data.keys() - REQUIRED_FIELDS - {"policy"}
    if missing:
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"unexpected fields: {', '.join(sorted(extra))}")
    settings = data.pop("policy", {})
    if not isinstance(settings, dict):
        raise ValueError("policy must be a JSON object")
    return assess(**data, policy=Policy(**settings))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="UTF-8 JSON file, or - for stdin")
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            report = _evaluate(sys.stdin.buffer)
        else:
            with Path(args.input).open("rb") as stream:
                report = _evaluate(stream)
    except (OSError, OverflowError, TypeError, ValueError, RecursionError) as error:
        print(f"warpqa: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"schema_version": 1, **asdict(report)}, allow_nan=False, sort_keys=True))
    return 0 if report.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
