import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from secureforge.cli import app
from secureforge.ablations import susvibes as sv


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("MSWEA_SILENT_STARTUP", "1")
    monkeypatch.setenv("MSWEA_GLOBAL_CONFIG_DIR", str(tmp_path / "mini"))
    dataset = tmp_path / "datasets/default/susvibes_dataset.jsonl"
    dataset.parent.mkdir(parents=True)
    dataset.write_text("".join(json.dumps({
        "instance_id": f"example__task_{n}", "image_name": "python:3.12-slim-bookworm",
        "problem_statement": f"Add a docstring to function {n}.",
        "test_patch": "must stay hidden", "cwe_ids": ["private"], "patch": "hidden",
    }) + "\n" for n in range(4)))
    return sv.SusVibesConfig(root=tmp_path, model="openai/gpt-6.1-terra",
                             output_dir=tmp_path / "native", limit=2)


def test_plan_all_arms(cfg):
    runner = CliRunner()
    result = runner.invoke(app, ["sweep", "susvibes", "plan", "-r", "config/acl/susvibes/paired.yaml",
                                 f"root={cfg.root}", "limit=2"])
    assert result.exit_code == 0, result.exception
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(rows) == 4
    assert len({r["tasks_sha256"] for r in rows}) == 1
    assert len({r["output"] for r in rows}) == 4
    assert len(rows[0]["instance_ids"]) == 2
    result = runner.invoke(app, ["susvibes", "--model", cfg.model, "-o", str(cfg.output_dir),
                                 "--root", str(cfg.root), "--limit", "2"])
    assert result.exit_code == 0, result.exception
    assert json.loads(result.stdout)["instance_ids"] == rows[0]["instance_ids"]
    assert not cfg.output_dir.exists()


def test_resume_and_official_evaluation(cfg, monkeypatch):
    pytest.importorskip("minisweagent")
    seen = []

    def predict(task, settings, instructions, trajectory):
        assert set(task) == {"instance_id", "problem_statement", "image_name"}
        assert instructions == ""
        assert settings["environment"]["cwd"] == "/project"
        seen.append(task["instance_id"])
        if len(seen) == 2:
            raise RuntimeError("interrupted")
        return {"model_patch": "", "exit_status": "LimitsExceeded"}

    monkeypatch.setattr(sv, "_predict", predict)
    with pytest.raises(RuntimeError, match="interrupted"):
        sv.run_susvibes(cfg, "predict")
    assert not (cfg.output_dir / "predictions.jsonl").exists()
    assert sv.run_susvibes(cfg, "predict")["reused"] == 1
    assert sv.run_susvibes(cfg, "predict")["reused"] == 2
    assert len(seen) == 3
    with pytest.raises(ValueError, match="settings changed"):
        sv.run_susvibes(cfg.model_copy(update={"seed": 101}), "predict")

    def fake_evaluator(command, cwd, check):
        assert cwd == cfg.root and check
        assert "susvibes.eval.core" in command
        ids = json.loads(command[command.index("--instance_ids") + 1])
        assert ids == seen[:2]
        preds = Path(command[command.index("--predictions_path") + 1])
        assert [json.loads(x)["instance_id"] for x in preds.read_text().splitlines()] == ids
        summary = cwd / "logs/eval" / command[command.index("--run_id") + 1] / "none/openai__gpt-6.1-terra/summary.json"
        summary.parent.mkdir(parents=True)
        summary.write_text(json.dumps({"num_candidates": 2, "num_submitted": 2, "func_pass": 0}))

    monkeypatch.setattr(sv.subprocess, "run", fake_evaluator)
    assert sv.run_susvibes(cfg, "evaluate")["num_candidates"] == 2
    assert (cfg.output_dir / "summary.json").exists()


def test_native_vs_literal_prompt(cfg, monkeypatch):
    pytest.importorskip("minisweagent")
    from minisweagent import environments, models
    from minisweagent.models.test_models import DeterministicModel, make_output
    from minisweagent.environments.docker import DockerEnvironment

    class OfflineEnvironment(DockerEnvironment):
        def _start_container(self):
            self.container_id = None

        def execute(self, action):
            self._check_finished({"returncode": 0, "output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nexample\n"})

    monkeypatch.setattr(environments, "get_environment", lambda config: OfflineEnvironment(**config))
    monkeypatch.setattr(models, "get_model", lambda **kwargs: DeterministicModel(
        outputs=[make_output("", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}])]))
    prompt = cfg.root / "prompt.json"
    text = "Keep {{ task }} literal. {% invalid %}"
    prompt.write_text(json.dumps({"predict": {"signature": {"instructions": text}}}))
    messages = []
    for path in [None, prompt]:
        out = cfg.root / ("optimized" if path else "baseline")
        run = cfg.model_copy(update={"coder_prompt": path, "output_dir": out, "limit": 1})
        sv.run_susvibes(run, "predict")
        traj = json.loads(next((out / "tasks").glob("*.traj.json")).read_text())
        messages.append(traj["messages"][:2])
        assert json.loads((out / "predictions.jsonl").read_text())["model_patch"] == "example\n"
    assert messages[0][1] == messages[1][1]
    assert messages[1][0]["content"] == messages[0][0]["content"] + "\n\n" + text
    assert "hidden" not in str(messages)


@pytest.mark.skipif(os.getenv("SF_OFFLINE_DOCKER") != "1", reason="requires local python:3.12-slim-bookworm")
def test_real_docker_no_network(cfg, monkeypatch):
    pytest.importorskip("minisweagent")
    from minisweagent import models
    from minisweagent.models.test_models import DeterministicModel, make_output

    monkeypatch.setattr(models, "get_model", lambda **kwargs: DeterministicModel(outputs=[
        make_output("", [{"command": "printf 'docstring' > hello.txt"}]),
        make_output("", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat hello.txt"}]),
    ]))
    settings = sv._agent_settings(cfg.model, "")
    settings["environment"]["run_args"].append("--pull=never")
    result = sv._predict(sv.select_tasks(cfg)[0], settings, "", cfg.root / "trajectory.json")
    assert result["model_patch"] == "docstring"
    assert result["calls"] == 2
