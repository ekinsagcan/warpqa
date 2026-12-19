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
INPUT_ERRORS = (OverflowError, TypeError, ValueError, RecursionError)


def _evaluate(raw: bytes) -> Report:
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


def _write_report(report: Report, *, line_number: int | None = None) -> None:
    result = {"schema_version": 1, **asdict(report)}
    if line_number is not None:
        result["line_number"] = line_number
    print(json.dumps(result, allow_nan=False, sort_keys=True))


def _run_jsonl(stream: BinaryIO) -> int:
    rejected = False
    # Allow room for CRLF without reading an unbounded line into memory.
    lines = iter(lambda: stream.readline(MAX_INPUT_BYTES + 2), b"")
    for line_number, raw in enumerate(lines, start=1):
        raw = raw[:-2] if raw.endswith(b"\r\n") else raw.removesuffix(b"\n")
        try:
            if len(raw) > MAX_INPUT_BYTES:
                raise ValueError("input exceeds 16 MiB")
            if not raw.strip():
                continue
            report = _evaluate(raw)
        except INPUT_ERRORS as error:
            raise ValueError(f"line {line_number}: {error}") from error
        _write_report(report, line_number=line_number)
        rejected = rejected or not report.accepted
    return int(rejected)


def _run(stream: BinaryIO, *, jsonl: bool) -> int:
    if jsonl:
        return _run_jsonl(stream)
    raw = stream.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("input exceeds 16 MiB")
    report = _evaluate(raw)
    _write_report(report)
    return int(not report.accepted)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="UTF-8 input file, or - for stdin")
    parser.add_argument("--jsonl", action="store_true", help="read one JSON object per line")
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            return _run(sys.stdin.buffer, jsonl=args.jsonl)
        with Path(args.input).open("rb") as stream:
            return _run(stream, jsonl=args.jsonl)
    except (OSError, *INPUT_ERRORS) as error:
        print(f"warpqa: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
