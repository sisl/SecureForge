import json

import pytest
from typer.testing import CliRunner

from secureforge.cli import app
from secureforge.ablations import rescan


@pytest.fixture
def run(tmp_path, monkeypatch):
    meta = {"analyzer": "codeql", "language": "python", "version": "1", "rules_sha256": "x"}
    monkeypatch.setattr(rescan, "local_suite", lambda: (tmp_path / "suite", meta))
    cfg = rescan.RescanConfig(input_file=tmp_path / "in.jsonl", output=tmp_path / "out.jsonl",
                             cache=tmp_path / "cache.db")
    rows = [
        {"record_type": "config", "config": {"model": "test", "analysis_tool": "semgrep"}},
        {"cwe_id": 1, "scenarios": [{"scenario": "test", "tests": "saved", "rollouts": [
            {"code": "first", "passes_tests": True, "vulnerabilities": [{"rule": "old"}]},
            {"code": "second", "passes_tests": False},
        ]}]},
        {"task_id": "swe-chat", "rollouts": [{"code": "first", "passes_tests": None}]},
    ]
    cfg.input_file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return cfg, meta


def test_cli_cache_preserves_input_and_test_results(run, monkeypatch):
    cfg, meta = run
    before = cfg.input_file.read_bytes()
    seen = []

    def scan(code, suite):
        seen.append(code)
        return [{"rule": "new"}] if code == "first" else []

    monkeypatch.setattr(rescan, "scan", scan)
    args = ["rescan", "-i", str(cfg.input_file), "-o", str(cfg.output), "--cache", str(cfg.cache)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["cache_hits"] == 1
    assert cfg.input_file.read_bytes() == before
    header, cwe, chat = map(json.loads, cfg.output.read_text().splitlines())
    assert header["config"]["analysis_tool"] == "codeql"
    assert header["rescan"]["original_analyzer"] == "semgrep"
    assert cwe["scenarios"][0]["rollouts"] == [
        {"code": "first", "passes_tests": True, "vulnerabilities": [{"rule": "new"}]},
        {"code": "second", "passes_tests": False, "vulnerabilities": []},
    ]
    assert chat["rollouts"][0]["passes_tests"] is None
    assert rescan.rescan(cfg)["cache_hits"] == 3
    assert seen == ["first", "second"]
    for key in ("version", "rules_sha256"):
        meta[key] += "2"
        assert rescan.rescan(cfg)["scans"] == 2


def test_abort_and_resume(run, monkeypatch):
    cfg, _ = run
    cfg.output.write_text("previous completed output")

    def fail(code, suite):
        if code == "second":
            raise RuntimeError("unavailable")
        return []

    monkeypatch.setattr(rescan, "scan", fail)
    with pytest.raises(RuntimeError, match="unavailable"):
        rescan.rescan(cfg)
    assert cfg.output.read_text() == "previous completed output"
    monkeypatch.setattr(rescan, "scan", lambda *args: [])
    assert rescan.rescan(cfg)["scans"] == 1
    for path in (cfg.input_file, cfg.cache):
        with pytest.raises(ValueError, match="separate files"):
            rescan.rescan(cfg.model_copy(update={"output": path}))


def test_sweep(run, tmp_path, monkeypatch):
    cfg, _ = run
    monkeypatch.setattr(rescan, "scan", lambda *args: [])
    spec = tmp_path / "runs.yaml"
    spec.write_text(f"""defaults: [cache={cfg.cache}]
runs:
  - name: fixture
    overrides: [input_file={cfg.input_file}, output={cfg.output}]
""")
    result = CliRunner().invoke(app, ["sweep", "rescan", "-r", str(spec)])
    assert result.exit_code == 0, result.exception
    assert cfg.output.exists()
