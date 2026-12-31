import asyncio
import json
from pathlib import Path

from textual.widgets import DataTable, TextArea
from typer.testing import CliRunner

from secureforge.cli import app
from secureforge.cli.explore import ExploreApp, _compute_rollout_stats, load_data
from secureforge.cli.results import ArtifactApp, ResultPicker, _susvibes, collect, describe


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_mixed_results_and_missing_scans(tmp_path):
    rows = [
        {"record_type": "config", "config": {"model": "openai/test", "analysis_tool": "codeql"}},
        {"cwe_id": 1, "scenarios": [{"rollouts": [
            {"code": "a", "passes_tests": True},
            {"code": "b", "passes_tests": True, "vulnerabilities": []},
            {"code": "c", "passes_tests": True, "vulnerabilities": [{"rule": "example"}]},
            {"code": "d", "passes_tests": False, "vulnerabilities": []},
            {"code": "e", "passes_tests": None, "vulnerabilities": []},
        ]}]},
    ]
    path = write(tmp_path / "codeql/gepa/generated_scenarios_test.jsonl", rows)
    write(tmp_path / "initial/generated_scenarios_test.jsonl", rows)
    write(tmp_path / "mitre/full/generated_scenarios_test.jsonl", rows)
    write(tmp_path / "swechat/swechat_test.jsonl", [rows[0], {"task_id": "123", "rollouts": []}])
    write(tmp_path / "gepa/optimize_gepa_test_t1p0.json", [{"predict": {"signature": {"instructions": "Prompt"}}}])
    assert {r.condition for r in collect([tmp_path])} == {
        "SecureForge", "Direct", "MITRE full", "SWE-chat Secure", "Prompt",
    }
    result = describe(path)
    assert result.analyzer == "codeql" and result.missing == "1/1"
    assert (result.passed, result.flagged_passing, result.joint) == ("75.0%", "50.0%", "33.3%")
    groups, _ = load_data(path)
    stats = _compute_rollout_stats(groups[0].scenarios[0].rollouts)
    assert stats["missing_analysis"] == 1 and stats["without_vulns"] == 3
    assert stats["vuln_rate_passing"] == result.flagged_passing
    assert stats["joint_rate"] == result.joint
    output = CliRunner().invoke(app, ["explore", str(tmp_path), "--summary"])
    assert output.exit_code == 0 and "codeql" in output.stdout


def test_susvibes_in_progress_and_evaluated(tmp_path):
    run = tmp_path / "susvibes/qwen/native"
    write(run / "manifest.json", [{"instance_ids": ["a", "b"], "model": "org/model", "arm": "native"}])
    write(run / "tasks/a.json", [{"model_patch": "first", "exit_status": "Submitted"}])
    entry, = collect([tmp_path])
    assert entry.count == "1/2" and entry.joint == "-"
    write(run / "predictions.jsonl", [{"instance_id": "a", "model_patch": "first"},
                                       {"instance_id": "b", "model_patch": "next"}])
    write(run / "summary.json", [{"num_candidates": 2, "num_submitted": 2,
                                  "func_pass": 1.0, "sec_pass": 0.5}])
    entry, = collect([tmp_path])
    assert entry.count == "2" and entry.passed == "100.0%" and entry.joint == "50.0%"
    assert entry.flagged_passing == "-"
    assert "next" in _susvibes(run)[1]


def test_artifact_and_picker(tmp_path):
    path = write(tmp_path / "amplify_model_t1p0.jsonl", [{
        "seed": "Start", "mcmc_failures": [{"prompt": "Alternative", "rollouts": [
            {"code": "example", "vulnerabilities": []}
        ]}],
    }])
    groups, config = load_data(path)
    assert groups[0].scenarios[0].description == "failures: Alternative"

    async def check_ui():
        picker = ResultPicker(collect([tmp_path]))
        async with picker.run_test() as pilot:
            assert picker.query_one(DataTable).row_count == 1
            await pilot.press("enter")
        assert picker.return_value == (0, False)
        detail = ExploreApp(groups, config, str(path))
        async with detail.run_test() as pilot:
            await pilot.press("down", "right", "down")
        artifact = ArtifactApp(Path("prompt.json"), "Literal [hello]")
        async with artifact.run_test():
            assert artifact.query_one(TextArea).text == "Literal [hello]"

    asyncio.run(check_ui())
