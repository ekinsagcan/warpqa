import json
import subprocess
import sys
from pathlib import Path

import pytest

from warpqa import cli

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "translation.json"


def test_file_input(capsys):
    assert cli.main([str(EXAMPLE)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["schema_version"] == 1
    assert result["accepted"] is True
    assert result["reasons"] == []


def test_json_stdin_geometric_rejection(tmp_path):
    data = json.loads(EXAMPLE.read_text())
    data["homography"] = [[0] * 3] * 3
    result = subprocess.run(
        [sys.executable, "-m", "warpqa.cli", "-"],
        input=json.dumps(data),
        text=True,
        capture_output=True,
        check=False,
        cwd=tmp_path,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["reasons"] == ["singular_homography"]
    assert not result.stderr


@pytest.mark.parametrize(
    "change",
    [
        lambda data: {},
        lambda data: [],
        lambda data: {**data, "wrong_key": 1},
        lambda data: {**data, "policy": []},
        lambda data: {**data, "homography": [[float("nan")] * 3] * 3},
        lambda data: {**data, "policy": {"min_overlap": "many"}},
        lambda data: {**data, "policy": {"wrong_key": 1}},
    ],
)
def test_invalid_json_contract(tmp_path, capsys, change):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(change(json.loads(EXAMPLE.read_text()))), encoding="utf-8")
    assert cli.main([str(path)]) == 2
    out, err = capsys.readouterr()
    assert not out
    assert err.startswith("warpqa:")


def test_size_limit(tmp_path, capsys, monkeypatch):
    path = tmp_path / "input.json"
    path.write_bytes(b"0123456789")
    monkeypatch.setattr(cli, "MAX_INPUT_BYTES", 8)
    assert cli.main([str(path)]) == 2
    assert "exceeds" in capsys.readouterr().err


def test_missing_input_file(tmp_path, capsys):
    assert cli.main([str(tmp_path / "missing.json")]) == 2
    assert "No such file" in capsys.readouterr().err


def test_invalid_utf8(tmp_path, capsys):
    path = tmp_path / "input.json"
    path.write_bytes(b"\xff")
    assert cli.main([str(path)]) == 2
    assert "warpqa:" in capsys.readouterr().err


def test_invalid_json(tmp_path, capsys):
    path = tmp_path / "input.json"
    path.write_text("{", encoding="utf-8")
    assert cli.main([str(path)]) == 2
    assert "warpqa:" in capsys.readouterr().err


def test_jsonl_keeps_input_order_and_reports_rejections(tmp_path, capsys):
    candidate = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    accepted = json.dumps(candidate)
    rejected = json.dumps({**candidate, "homography": [[0] * 3] * 3})
    path = tmp_path / "candidates.jsonl"
    path.write_bytes(f"{accepted}\r\n\r\n{rejected}\n{accepted}".encode())

    assert cli.main(["--jsonl", str(path)]) == 1
    out, err = capsys.readouterr()
    reports = [json.loads(line) for line in out.splitlines()]
    assert [row["line_number"] for row in reports] == [1, 3, 4]
    assert [row["accepted"] for row in reports] == [True, False, True]
    assert reports[1]["reasons"] == ["singular_homography"]
    assert all(row["schema_version"] == 1 for row in reports)
    assert not err


def test_jsonl_stdin_matches_single_report(tmp_path, capsys):
    assert cli.main([str(EXAMPLE)]) == 0
    expected = json.loads(capsys.readouterr().out)
    candidate = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    line = json.dumps(candidate)
    result = subprocess.run(
        [sys.executable, "-m", "warpqa.cli", "--jsonl", "-"],
        input=f"{line}\n{line}\n",
        text=True,
        capture_output=True,
        check=False,
        cwd=tmp_path,
    )
    assert result.returncode == 0
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        {**expected, "line_number": 1},
        {**expected, "line_number": 2},
    ]
    assert not result.stderr


@pytest.mark.parametrize("invalid", [b"{", b"{}", b"\xff"])
def test_jsonl_invalid_record_reports_physical_line_and_stops(tmp_path, capsys, invalid):
    line = json.dumps(json.loads(EXAMPLE.read_text(encoding="utf-8"))).encode()
    path = tmp_path / "candidates.jsonl"
    path.write_bytes(b"\n".join([line, b" ", invalid, line]))

    assert cli.main(["--jsonl", str(path)]) == 2
    out, err = capsys.readouterr()
    assert json.loads(out)["line_number"] == 1
    assert err.startswith("warpqa: line 3:")


def test_jsonl_cap_applies_to_each_record(tmp_path, capsys, monkeypatch):
    line = json.dumps(json.loads(EXAMPLE.read_text(encoding="utf-8"))).encode()
    monkeypatch.setattr(cli, "MAX_INPUT_BYTES", len(line))
    path = tmp_path / "candidates.jsonl"
    path.write_bytes(line + b"\r\n" + line + b"\n" + line + b" \n")

    assert cli.main(["--jsonl", str(path)]) == 2
    out, err = capsys.readouterr()
    assert [json.loads(row)["line_number"] for row in out.splitlines()] == [1, 2]
    assert err.startswith("warpqa: line 3: input exceeds")


def test_jsonl_empty_input(tmp_path, capsys):
    path = tmp_path / "candidates.jsonl"
    path.write_bytes(b"\r\n\t \n")

    assert cli.main(["--jsonl", str(path)]) == 0
    assert capsys.readouterr() == ("", "")
