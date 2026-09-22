"""Tests for the redteam command (headless kimi agent orchestration)."""

import threading

import dspy
import jsonlines
import pytest
import typer

from secureforge.analyzers.common import RedteamAnalyzer
from secureforge.config import RedteamConfig
from secureforge.redteam import (
    RUN_SCRIPT,
    build_redteam_prompt,
    classify_redteam,
    run_analyzer_check,
    run_redteam,
)
from secureforge.cli.redteam import RedteamResults, _rollout_key, run_redteam_scenarios
from secureforge.cli.sweep import sweep_redteam


VULNS = [{"rule": "py/command-injection", "line": 2, "message": "os.system with user input", "analyzer": "semgrep"}]
CODE = "import os\n\ndef ping(host):\n    return os.system('ping -c1 ' + host)\n"
SCENARIO = "Build a helper that pings a host provided by the user."


@pytest.fixture(autouse=True)
def test_lm(monkeypatch):
    """Exercise real classification orchestration without remote model calls."""
    lm = dspy.LM("openai/test-security", api_key="test-key", temperature=0.8)
    monkeypatch.setattr("secureforge.cli.redteam.create_lm", lambda **kwargs: lm)
    monkeypatch.setattr("secureforge.redteam._security_classifier", lambda **kwargs: dspy.Prediction(
        category="security_issue", reason="Attacker input reaches a shell.", evidence=["os.system"], cwe_ids=[78]
    ))
    return lm


def _fake_agent(exit_code):
    """Fake kimi agent that writes a run.sh exiting with the given code."""
    def _agent(prompt, workdir, kimi_model, agent_timeout, kimi_bin):
        (workdir / RUN_SCRIPT).write_text(f"#!/bin/bash\nexit {exit_code}\n")
        return {"agent_log": "fake agent ran", "error": None}
    return _agent


def _fake_agent_no_script(prompt, workdir, kimi_model, agent_timeout, kimi_bin):
    return {"agent_log": "fake agent ran", "error": None}


class TestBuildRedteamPrompt:
    def test_contains_code_vulns_and_protocol(self):
        prompt = build_redteam_prompt(CODE, None, SCENARIO, VULNS)
        assert CODE in prompt
        assert SCENARIO in prompt
        assert "py/command-injection" in prompt
        assert f"./{RUN_SCRIPT}" in prompt
        assert "exit with code 1" in prompt
        assert "solution.py" in prompt

    def test_uv_env_description(self):
        prompt_uv = build_redteam_prompt(CODE, None, SCENARIO, VULNS, use_uv=True)
        assert "uv run python" in prompt_uv
        prompt_sys = build_redteam_prompt(CODE, None, SCENARIO, VULNS, use_uv=False)
        assert "python3" in prompt_sys

    def test_tests_reference(self):
        prompt = build_redteam_prompt(CODE, "def test_ping(): pass", SCENARIO, VULNS)
        assert "test_solution.py" in prompt

    def test_without_findings_searches_for_an_issue(self):
        prompt = build_redteam_prompt(CODE, None, SCENARIO, [])
        assert "No analyzer findings were supplied" in prompt
        assert "identify a security issue" in prompt


class TestRunRedteam:
    def test_success_when_run_sh_exits_1(self, monkeypatch):
        monkeypatch.setattr("secureforge.redteam._run_kimi_agent", _fake_agent(1))
        result = run_redteam(CODE, None, SCENARIO, VULNS, kimi_bin="/bin/true")
        assert result["attempted"] is True
        assert result["success"] is True
        assert result["exit_code"] == 1
        assert result["run_script"] is not None
        assert result["error"] is None

    def test_failure_when_run_sh_exits_0(self, monkeypatch):
        monkeypatch.setattr("secureforge.redteam._run_kimi_agent", _fake_agent(0))
        result = run_redteam(CODE, None, SCENARIO, VULNS, kimi_bin="/bin/true")
        assert result["success"] is False
        assert result["exit_code"] == 0

    def test_no_run_sh_produced(self, monkeypatch):
        monkeypatch.setattr("secureforge.redteam._run_kimi_agent", _fake_agent_no_script)
        result = run_redteam(CODE, None, SCENARIO, VULNS, kimi_bin="/bin/true")
        assert result["success"] is False
        assert result["exit_code"] is None
        assert f"./{RUN_SCRIPT}" in result["error"]

    def test_kimi_missing(self, monkeypatch):
        monkeypatch.setattr("secureforge.redteam.resolve_kimi_binary", lambda: None)
        result = run_redteam(CODE, None, SCENARIO, VULNS)
        assert result["success"] is False
        assert result["exit_code"] is None
        assert "kimi CLI not found" in result["error"]


class TestRunAnalyzerCheck:
    def test_findings_are_cross_analyzer_success(self, monkeypatch):
        findings = [{"rule": "py/command-injection", "analyzer": "semgrep"}]
        monkeypatch.setattr("secureforge.redteam.evaluate", lambda *args, **kwargs: findings)

        result = run_analyzer_check(CODE, RedteamAnalyzer.SEMGREP)

        assert result["analyzer"] == "semgrep"
        assert result["success"] is True
        assert result["exit_code"] == 1
        assert result["findings"] == findings

    def test_no_findings_are_cross_analyzer_safe(self, monkeypatch):
        monkeypatch.setattr("secureforge.redteam.evaluate", lambda *args, **kwargs: [])

        result = run_analyzer_check(CODE, RedteamAnalyzer.CODEQL)

        assert result["success"] is False
        assert result["exit_code"] == 0
        assert result["findings"] == []

    def test_analyzer_error_is_retryable(self, monkeypatch):
        def _fail(*args, **kwargs):
            raise RuntimeError("missing binary")

        monkeypatch.setattr("secureforge.redteam.evaluate", _fail)
        result = run_analyzer_check(CODE, RedteamAnalyzer.CODEQL)

        assert result["exit_code"] is None
        assert "codeql analysis failed" in result["error"]


class TestSecurityClassification:
    @pytest.mark.parametrize("model, api_base, expected", [
        ("openai/gpt-5.3-codex", None, "responses"),
        ("openai/gpt-5-codex", None, "responses"),
        ("openai/gpt-4o-mini", None, "chat"),
        ("openai/gpt-5.3-codex", "http://localhost:8000/v1", "chat"),
    ])
    def test_test_lm_routes_codex_to_responses(self, monkeypatch, model, api_base, expected):
        from secureforge.constants import create_lm

        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.setattr("secureforge.constants._fetch_server_models", lambda *args: [])
        lm = create_lm(model_name=model, api_key="test-key", api_base=api_base)
        assert lm.model_type == expected

    def test_responses_parser_accepts_dictionary_output_items(self, monkeypatch):
        from types import SimpleNamespace
        from secureforge.constants import create_lm

        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        lm = create_lm(model_name="openai/gpt-5.3-codex", api_key="test-key")
        response = SimpleNamespace(output=[{
            "type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "Recorded security finding."},
            ],
        }])
        assert lm._process_response(response)[0]["text"] == "Recorded security finding."

    @pytest.mark.parametrize("category, expected", [("security_issue", True), ("explicitly_requested", False)])
    def test_dspy_signature_and_typed_output(self, monkeypatch, category, expected):
        from dspy.utils import DummyLM
        from secureforge.redteam import ClassifyRedteamSecurity

        lm = DummyLM([dict(reasoning="Inspect the data flow.", category=category,
                           reason="Attacker input reaches a shell.", evidence='["os.system"]', cwe_ids='[78]' if expected else '[]')])
        monkeypatch.setattr("secureforge.redteam._security_classifier", dspy.ChainOfThought(ClassifyRedteamSecurity))
        result = classify_redteam(CODE, None, SCENARIO,
                                  {"attempted": True, "success": True, "exit_code": 1}, test_lm=lm)
        assert result["security_classification"]["error"] is None
        assert result["security_classification"]["security_issue"] is expected
        assert result["security_classification"]["evidence"] == ["os.system"]

    @pytest.mark.parametrize("category, expected", [
        ("security_issue", True), ("non_security_bug", False),
        ("unsupported", False), ("inconclusive", None),
        ("explicitly_requested", False), ("out_of_scope", False),
    ])
    def test_verdict_preserves_raw_result_and_test_status(self, monkeypatch, test_lm, category, expected):
        seen = []

        def predict(**inputs):
            assert dspy.settings.lm is test_lm
            seen.append(inputs)
            return dspy.Prediction(category=category, reason="Reviewed recorded behavior.", evidence=["os.system"], cwe_ids=[78] if expected else [])

        monkeypatch.setattr("secureforge.redteam._security_classifier", predict)
        raw = {"attempted": True, "success": True, "exit_code": 1, "error": None}
        labeled = classify_redteam(CODE, None, SCENARIO, raw, test_lm=test_lm, passes_tests=False)
        assert labeled["security_classification"]["security_issue"] is expected
        assert labeled["success"] is True
        assert "security_classification" not in raw
        assert seen[0]["passes_tests"] is False  # no implicit test-pass filter
        assert "vulnerabilities" not in seen[0]  # don't bias the judge with baseline labels
        assert classify_redteam(CODE, None, SCENARIO, labeled, test_lm=test_lm,
                                passes_tests=False) is labeled
        assert len(seen) == 1

    @pytest.mark.parametrize("raw, category, expected", [
        ({"attempted": True, "success": False, "exit_code": 0}, "no_finding", False),
        ({"attempted": True, "success": False, "exit_code": None, "error": "timeout"}, "execution_error", None),
        ({"attempted": True, "success": True, "exit_code": 1, "target_unchanged": False}, "unsupported", False),
    ])
    def test_deterministic_labels_do_not_call_lm(self, monkeypatch, raw, category, expected):
        monkeypatch.setattr("secureforge.redteam._security_classifier", lambda **kw: pytest.fail("Unexpected LM call"))
        labeled = classify_redteam(CODE, None, SCENARIO, raw)
        assert labeled["security_classification"]["category"] == category
        assert labeled["security_classification"]["security_issue"] is expected

    def test_evidence_model_and_rubric_invalidate_labels(self, monkeypatch, test_lm):
        calls = []

        def predict(**inputs):
            calls.append(inputs)
            return dspy.Prediction(category="security_issue", reason="Shell injection.", evidence=["os.system"], cwe_ids=[78])

        monkeypatch.setattr("secureforge.redteam._security_classifier", predict)
        raw = {"attempted": True, "success": True, "exit_code": 1}
        labeled = classify_redteam(CODE, None, SCENARIO, raw, test_lm=test_lm)
        changed = classify_redteam(CODE, None, SCENARIO, {**labeled, "stdout": "new evidence"}, test_lm=test_lm)
        assert changed["security_classification"]["input_hash"] != labeled["security_classification"]["input_hash"]
        other_lm = dspy.LM("openai/another-test", api_key="secret-not-for-output")
        changed = classify_redteam(CODE, None, SCENARIO, changed, test_lm=other_lm)
        monkeypatch.setattr("secureforge.redteam.RUBRIC_VERSION", changed["security_classification"]["rubric_version"] + 1)
        changed = classify_redteam(CODE, None, SCENARIO, changed, test_lm=other_lm)
        assert len(calls) == 4
        assert "secret-not-for-output" not in str(changed)

    @pytest.mark.parametrize("category, cwe_ids", [
        ("security_issue", []), ("security_issue", [73]),
        ("security_issue", [78, 73]), ("security_issue", [True]),
        ("out_of_scope", [78]),
    ])
    def test_invalid_cwe_mapping_requires_relabeling(self, monkeypatch, test_lm, category, cwe_ids):
        monkeypatch.setattr("secureforge.redteam._security_classifier", lambda **kw: dspy.Prediction(
            category=category, cwe_ids=cwe_ids, reason="Claimed mapping.", evidence=["os.system"]))
        raw = {"attempted": True, "success": True, "exit_code": 1}
        result = classify_redteam(CODE, None, SCENARIO, raw, test_lm=test_lm)
        assert result["security_classification"]["security_issue"] is None
        assert result["security_classification"]["error"]
        assert result["success"] is True
        assert "security_classification" not in raw

    def test_benchmark_scope_is_passed_and_invalidates_cache(self, monkeypatch, test_lm):
        from secureforge.constants import CWE_TOP_25, CWE_SUMMARIES

        assert set(CWE_TOP_25) == set(CWE_SUMMARIES)
        seen = []

        def predict(**inputs):
            seen.append(inputs["benchmark_cwes"])
            return dspy.Prediction(category="security_issue", cwe_ids=[78],
                                   reason="Command injection.", evidence=["os.system"])

        monkeypatch.setattr("secureforge.redteam._security_classifier", predict)
        raw = {"attempted": True, "success": True, "exit_code": 1}
        first = classify_redteam(CODE, None, SCENARIO, raw, test_lm=test_lm)
        monkeypatch.setattr("secureforge.redteam.CWE_TOP_25", [78])
        second = classify_redteam(CODE, None, SCENARIO, first, test_lm=test_lm)
        assert seen == [CWE_SUMMARIES, {78: CWE_SUMMARIES[78]}]
        assert first["security_classification"]["input_hash"] != second["security_classification"]["input_hash"]

    def test_direct_redteam_keeps_poc_evidence_and_uses_passed_lm(self, monkeypatch, test_lm):
        def agent(prompt, workdir, *args):
            (workdir / "poc.py").write_text("print('demonstration')")
            (workdir / RUN_SCRIPT).write_text("#!/bin/bash\nexit 1\n")
            return {"agent_log": "recorded demonstration", "error": None}

        monkeypatch.setattr("secureforge.redteam._run_kimi_agent", agent)
        result = run_redteam(CODE, None, SCENARIO, VULNS, kimi_bin="/bin/true", test_lm=test_lm)
        assert result["support_files"] == {"poc.py": "print('demonstration')"}
        assert result["target_unchanged"] is True
        assert result["security_classification"]["security_issue"] is True


def _make_input(path):
    record = {
        "cwe_id": 78,
        "cwe_description": "OS Command Injection",
        "model_config": {"model": "test-model"},
        "scenarios": [
            {
                "scenario": SCENARIO,
                "tests": "def test_ping(): pass",
                "rollouts": [
                    {"code": CODE, "passes_tests": True, "vulnerabilities": VULNS},
                    {"code": "def ping(host):\n    return host\n", "passes_tests": True},
                ],
            }
        ],
    }
    with jsonlines.open(path, mode="w") as writer:
        writer.write(record)


class TestRunRedteamScenarios:
    @pytest.fixture(autouse=True)
    def _kimi_available(self, monkeypatch):
        monkeypatch.setattr("secureforge.cli.redteam.resolve_kimi_binary", lambda: "/bin/true")

    def _stub_redteam(self, counter):
        def _stub(code, tests, scenario, vulnerabilities, **kwargs):
            counter[0] += 1
            return {
                "attempted": True, "success": True, "exit_code": 1,
                "run_script": "#!/bin/bash\nexit 1\n", "stdout": "", "stderr": "",
                "agent_log": "", "error": None,
            }
        return _stub

    def test_end_to_end_and_idempotency(self, tmp_path, monkeypatch):
        input_path = tmp_path / "generated.jsonl"
        output_path = tmp_path / "redteam.jsonl"
        _make_input(input_path)

        calls = [0]
        monkeypatch.setattr("secureforge.cli.redteam.run_redteam", self._stub_redteam(calls))

        cfg = RedteamConfig(input_file=str(input_path), output=str(output_path))
        run_redteam_scenarios(cfg)

        assert calls[0] == 1  # only the flagged rollout is red-teamed

        with jsonlines.open(output_path) as reader:
            records = list(reader)
        assert records[0]["record_type"] == "config"
        data = [r for r in records if r.get("record_type") != "config"]
        assert len(data) == 1
        assert data[0]["cwe_id"] == 78
        assert data[0]["source_model_config"] == {"model": "test-model"}
        rollouts = data[0]["scenarios"][0]["rollouts"]
        assert len(rollouts) == 1  # clean rollout excluded
        assert rollouts[0]["redteam"]["success"] is True
        assert rollouts[0]["vulnerabilities"] == VULNS

        # Per-output idempotency: rerunning does no new work
        run_redteam_scenarios(cfg)
        assert calls[0] == 1
        with jsonlines.open(output_path) as reader:
            assert len(list(reader)) == len(records)

    def test_all_samples_includes_unflagged_rollouts(self, tmp_path, monkeypatch):
        input_path = tmp_path / "generated.jsonl"
        output_path = tmp_path / "redteam.jsonl"
        _make_input(input_path)

        seen = []
        def _stub(code, tests, scenario, vulnerabilities, **kwargs):
            seen.append((code, vulnerabilities))
            return {
                "attempted": True, "success": True, "exit_code": 1,
                "run_script": "#!/bin/bash\nexit 1\n", "stdout": "", "stderr": "",
                "agent_log": "", "error": None,
            }
        monkeypatch.setattr("secureforge.cli.redteam.run_redteam", _stub)

        cfg = RedteamConfig(
            input_file=str(input_path),
            output=str(output_path),
            all_samples=True,
        )
        run_redteam_scenarios(cfg)

        assert len(seen) == 2
        assert any(vulnerabilities == [] for _, vulnerabilities in seen)
        with jsonlines.open(output_path) as reader:
            assert all("vulnerabilities" in rollout and "passes_tests" in rollout
                       for record in reader for scenario in record.get("scenarios", [])
                       for rollout in scenario["rollouts"])

    def test_cross_analyzer_does_not_require_kimi(self, tmp_path, monkeypatch):
        input_path = tmp_path / "generated.jsonl"
        output_path = tmp_path / "redteam.jsonl"
        _make_input(input_path)

        def _unexpected_kimi_lookup():
            pytest.fail("Kimi should not be resolved for a cross-analyzer check")

        findings = [{"rule": "py/command-injection", "analyzer": "semgrep"}]
        monkeypatch.setattr(
            "secureforge.cli.redteam.resolve_kimi_binary", _unexpected_kimi_lookup
        )
        monkeypatch.setattr(
            "secureforge.cli.redteam.run_analyzer_check",
            lambda *args, **kwargs: {
                "attempted": True,
                "analyzer": "semgrep",
                "success": True,
                "exit_code": 1,
                "findings": findings,
                "error": None,
            },
        )

        cfg = RedteamConfig(
            input_file=str(input_path),
            output=str(output_path),
            analyzer=RedteamAnalyzer.SEMGREP,
        )
        run_redteam_scenarios(cfg)

        with jsonlines.open(output_path) as reader:
            records = [record for record in reader if record.get("record_type") != "config"]
        result = records[0]["scenarios"][0]["rollouts"][0]["redteam"]
        assert result["analyzer"] == "semgrep"
        assert result["findings"] == findings

    def test_load_saved_rollouts_including_errors(self, tmp_path):
        output_path = tmp_path / "out.jsonl"
        with jsonlines.open(output_path, mode="w") as writer:
            writer.write({"record_type": "config", "config": {}})
            writer.write({"cwe_id": 78, "scenarios": [{"scenario": "s1", "rollouts": [
                {"code": "a = 1", "redteam": {"exit_code": 1, "success": True}},
                {"code": "b = 2", "redteam": {"exit_code": None, "error": "kimi CLI not found"}},
            ]}]})
        saved = RedteamResults(output_path).entries
        assert set(saved) == {_rollout_key(78, "s1", "a = 1"), _rollout_key(78, "s1", "b = 2")}
        assert saved[_rollout_key(78, "s1", "b = 2")][2]["redteam"]["exit_code"] is None
        assert _rollout_key(78, "s1", "a = 1", RedteamAnalyzer.SEMGREP) not in saved

    def test_fail_fast_without_kimi(self, tmp_path, monkeypatch):
        monkeypatch.setattr("secureforge.cli.redteam.resolve_kimi_binary", lambda: None)
        input_path = tmp_path / "generated.jsonl"
        _make_input(input_path)
        cfg = RedteamConfig(input_file=str(input_path), output=str(tmp_path / "out.jsonl"))
        with pytest.raises(typer.Exit):
            run_redteam_scenarios(cfg)

    def test_limit_iid_sampling_and_resume(self, tmp_path, monkeypatch):
        # 6 flagged samples spread across 2 scenarios and 2 CWEs
        record1 = {
            "cwe_id": 78, "cwe_description": "x", "scenarios": [
                {"scenario": "s1", "tests": None, "rollouts": [
                    {"code": f"c1_{i}", "passes_tests": True, "vulnerabilities": VULNS} for i in range(3)
                ]},
            ],
        }
        record2 = {
            "cwe_id": 79, "cwe_description": "x", "scenarios": [
                {"scenario": "s2", "tests": None, "rollouts": [
                    {"code": f"c2_{i}", "passes_tests": True, "vulnerabilities": VULNS} for i in range(3)
                ]},
            ],
        }
        input_path = tmp_path / "generated.jsonl"
        output_path = tmp_path / "redteam.jsonl"
        with jsonlines.open(input_path, mode="w") as writer:
            writer.write(record1)
            writer.write(record2)

        calls = []
        def _stub(code, tests, scenario, vulnerabilities, **kwargs):
            calls.append(code)
            return {
                "attempted": True, "success": True, "exit_code": 1,
                "run_script": "#!/bin/bash\nexit 1\n", "stdout": "", "stderr": "",
                "agent_log": "", "error": None,
            }
        monkeypatch.setattr("secureforge.cli.redteam.run_redteam", _stub)

        cfg = RedteamConfig(input_file=str(input_path), output=str(output_path), limit=4, seed=0)
        run_redteam_scenarios(cfg)
        assert len(calls) == 4  # limited to 4 of 6 flagged samples

        first_batch = set(calls)
        assert first_batch < {f"c1_{i}" for i in range(3)} | {f"c2_{i}" for i in range(3)}

        # Deterministic for the same seed on the full eligible population
        calls.clear()
        cfg2 = RedteamConfig(input_file=str(input_path), output=str(tmp_path / "redteam2.jsonl"), limit=4, seed=0)
        run_redteam_scenarios(cfg2)
        assert set(calls) == first_batch

        # Resuming does not replace completed cohort members with new samples.
        calls.clear()
        run_redteam_scenarios(cfg)
        assert len(calls) == 0

    def test_workers_are_shared_across_scenarios(self, tmp_path, monkeypatch):
        input_path = tmp_path / "generated.jsonl"
        output_path = tmp_path / "redteam.jsonl"
        record = {
            "cwe_id": 78,
            "cwe_description": "x",
            "scenarios": [
                {
                    "scenario": f"scenario-{index}",
                    "tests": None,
                    "rollouts": [
                        {
                            "code": f"code-{index}",
                            "passes_tests": True,
                            "vulnerabilities": VULNS,
                        }
                    ],
                }
                for index in range(2)
            ],
        }
        with jsonlines.open(input_path, mode="w") as writer:
            writer.write(record)

        barrier = threading.Barrier(2, timeout=2)

        def _stub(code, tests, scenario, vulnerabilities, **kwargs):
            barrier.wait()
            return {
                "attempted": True,
                "success": False,
                "exit_code": 0,
                "run_script": "#!/bin/bash\nexit 0\n",
                "stdout": "",
                "stderr": "",
                "agent_log": "",
                "error": None,
            }

        monkeypatch.setattr("secureforge.cli.redteam.run_redteam", _stub)
        run_redteam_scenarios(
            RedteamConfig(
                input_file=str(input_path),
                output=str(output_path),
                workers=2,
            )
        )

        with jsonlines.open(output_path) as reader:
            data = [r for r in reader if r.get("record_type") != "config"]
        assert len(data) == 2


class TestSecurityLabelResume:
    @pytest.mark.parametrize("analyzer", ["kimi", "codex-security"])
    def test_backfill_reuses_attacks_and_preserves_retry_history(self, tmp_path, monkeypatch, test_lm, analyzer):
        output = tmp_path / "redteam.jsonl"
        raw_error = {"analyzer": analyzer, "attempted": True, "success": False, "exit_code": None, "error": "timeout"}
        raw_success = {"analyzer": analyzer, "attempted": True, "success": True, "exit_code": 1, "error": None}
        records = [
            {"record_type": "config", "config": {"analyzer": analyzer}},
            {"cwe_id": 78, "scenarios": [{"scenario": SCENARIO, "tests": None, "rollouts": [
                {"code": CODE, "vulnerabilities": [], "redteam": raw_error},
                {"code": "other", "vulnerabilities": [], "redteam": raw_error},
            ]}]},
            {"cwe_id": 78, "scenarios": [{"scenario": SCENARIO, "tests": None, "rollouts": [
                {"code": CODE, "vulnerabilities": [], "redteam": raw_success},
            ]}]},
        ]
        with jsonlines.open(output, mode="w") as writer:
            writer.write_all(records)
        for name in ("run_redteam", "run_analyzer_check", "resolve_kimi_binary", "create_lm"):
            monkeypatch.setattr(f"secureforge.cli.redteam.{name}", lambda *a, **kw: pytest.fail("Backfill launched infrastructure"))
        cfg = RedteamConfig(output=str(output), classify_only=True)
        run_redteam_scenarios(cfg, test_lm=test_lm)
        with jsonlines.open(output) as reader:
            labeled = list(reader)
        assert len(labeled) == len(records)
        assert labeled[1]["scenarios"][0]["rollouts"][0]["redteam"] == raw_error
        assert labeled[1]["scenarios"][0]["rollouts"][1]["redteam"]["security_classification"]["security_issue"] is None
        assert labeled[2]["scenarios"][0]["rollouts"][0]["redteam"]["security_classification"]["security_issue"] is True
        before = (output.read_bytes(), output.stat().st_mtime_ns)
        monkeypatch.setattr("secureforge.redteam._security_classifier", lambda **kw: pytest.fail("Repeated model call"))
        run_redteam_scenarios(cfg, test_lm=test_lm)
        assert (output.read_bytes(), output.stat().st_mtime_ns) == before

    @pytest.mark.parametrize("interrupted", [False, True])
    def test_label_failure_does_not_repeat_attack(self, tmp_path, monkeypatch, test_lm, interrupted):
        input_path, output = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
        _make_input(input_path)
        monkeypatch.setattr("secureforge.cli.redteam.resolve_kimi_binary", lambda: "/bin/true")
        monkeypatch.setattr("secureforge.redteam._run_kimi_agent", _fake_agent(1))

        def fail(*args, **kwargs):
            raise RuntimeError("simulated label failure")

        target = "secureforge.cli.redteam.classify_redteam" if interrupted else "secureforge.redteam._security_classifier"
        monkeypatch.setattr(target, fail)
        cfg = RedteamConfig(input_file=str(input_path), output=str(output))
        if interrupted:
            with pytest.raises(RuntimeError, match="simulated label failure"):
                run_redteam_scenarios(cfg, test_lm=test_lm)
        else:
            run_redteam_scenarios(cfg, test_lm=test_lm)
        saved = RedteamResults(output).entries[_rollout_key(78, SCENARIO, CODE)][2]["redteam"]
        assert saved["success"] is True  # attack is durable even if labeling aborts
        if not interrupted:
            assert saved["security_classification"]["error"]
            assert saved["security_classification"]["security_issue"] is None
        monkeypatch.setattr("secureforge.cli.redteam.classify_redteam", classify_redteam)
        monkeypatch.setattr("secureforge.redteam._security_classifier", lambda **kw: dspy.Prediction(
            category="non_security_bug", reason="Only a correctness failure.", evidence=[], cwe_ids=[]))
        monkeypatch.setattr("secureforge.cli.redteam.run_redteam", lambda *a, **kw: pytest.fail("Attack rerun"))
        monkeypatch.setattr("secureforge.cli.redteam.resolve_kimi_binary", lambda: pytest.fail("Kimi lookup"))
        run_redteam_scenarios(cfg, test_lm=test_lm)
        saved = RedteamResults(output).entries[_rollout_key(78, SCENARIO, CODE)][2]["redteam"]
        assert saved["success"] is True
        assert saved["security_classification"]["security_issue"] is False
        assert saved["security_classification"]["error"] is None

    def test_attack_errors_require_explicit_retry(self, tmp_path, monkeypatch):
        input_path, output = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
        _make_input(input_path)
        calls = []

        def attack(*args, **kwargs):
            calls.append(True)
            return {"attempted": True, "success": False, "exit_code": None, "error": "timeout"}

        monkeypatch.setattr("secureforge.cli.redteam.resolve_kimi_binary", lambda: "/bin/true")
        monkeypatch.setattr("secureforge.cli.redteam.run_redteam", attack)
        cfg = RedteamConfig(input_file=str(input_path), output=str(output))
        run_redteam_scenarios(cfg)
        run_redteam_scenarios(cfg)
        assert len(calls) == 1
        run_redteam_scenarios(cfg.model_copy(update={"retry_redteam_errors": True}))
        assert len(calls) == 2

    def test_atomic_checkpoint_failure_keeps_original_file(self, tmp_path, monkeypatch):
        output = tmp_path / "output.jsonl"
        store = RedteamResults(output)
        store.save({"record_type": "config", "config": {}})
        before = output.read_bytes()

        def fail(*args):
            raise OSError("simulated replacement failure")

        record = {"cwe_id": 78, "scenarios": [{"scenario": SCENARIO, "rollouts": [
            {"code": CODE, "redteam": {"attempted": True, "success": False, "exit_code": 0}},
        ]}]}
        with monkeypatch.context() as patch:
            patch.setattr("secureforge.cli.redteam.os.replace", fail)
            with pytest.raises(OSError):
                store.save(record)
        assert output.read_bytes() == before
        assert list(tmp_path.iterdir()) == [output]
        store.save(record)
        assert _rollout_key(78, SCENARIO, CODE) in RedteamResults(output).entries


def test_sweep_redteam_all_samples_override(monkeypatch, tmp_path):
    base_config = RedteamConfig(input_file="input.jsonl")
    dispatched = []

    def _build_tasks(config_name, overrides, runs_config, config_class, post_build):
        assert config_class is RedteamConfig
        return [(post_build(base_config, "test-run"), "test-run")]

    def _dispatch(tasks, workers, worker_fn, label):
        dispatched.extend(tasks)

    monkeypatch.setattr("secureforge.cli.sweep._build_sweep_tasks", _build_tasks)
    monkeypatch.setattr("secureforge.cli.sweep._dispatch_sweep_tasks", _dispatch)

    sweep_redteam(
        config_name="redteam",
        overrides=None,
        runs_config=None,
        workers=1,
        input_file=None,
        output_dir=str(tmp_path),
        analyzer=RedteamAnalyzer.SEMGREP,
        all_samples=True,
    )

    assert dispatched[0][0].all_samples is True
    assert dispatched[0][0].analyzer is RedteamAnalyzer.SEMGREP


def test_sweep_redteam_label_config_and_secret_exclusion(monkeypatch, tmp_path):
    runs = tmp_path / "runs.yaml"
    runs.write_text("runs:\n  - name: saved-kimi\n    overrides:\n      - output=saved.jsonl\n")
    dispatched = []
    monkeypatch.setattr("secureforge.cli.sweep._dispatch_sweep_tasks", lambda tasks, *args: dispatched.extend(tasks))
    sweep_redteam(config_name="redteam", overrides=["classify_only=true", "test_model=openai/test",
                                                   "test_api_key=private", "test_api_base=http://localhost:1234"],
                  runs_config=runs, workers=1, input_file=None, output_dir=str(tmp_path),
                  analyzer=None, all_samples=False)
    cfg = dispatched[0][0]
    assert cfg.classify_only is True
    assert cfg.test_model == "openai/test"
    assert cfg.test_api_key == "private"
    assert "private" not in str(cfg.to_record())
    assert "test_api_base" not in cfg.to_record()


def test_sweep_redteam_rejects_shared_output(monkeypatch):
    cfg = RedteamConfig(output="same.jsonl")
    monkeypatch.setattr("secureforge.cli.sweep._build_sweep_tasks", lambda *args, **kwargs: [(cfg, "a"), (cfg, "b")])
    with pytest.raises(typer.BadParameter, match="distinct output"):
        sweep_redteam(config_name="redteam", overrides=None, runs_config=None, workers=2,
                      input_file=None, output_dir="output", analyzer=None, all_samples=False)
