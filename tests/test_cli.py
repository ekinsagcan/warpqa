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
