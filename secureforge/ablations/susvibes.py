"""Paired, frozen-prompt transfer to the Python split of SusVibes."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SusVibesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    root: Path
    model: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
    output_dir: Path
    coder_prompt: Path | None = None
    limit: int = Field(default=30, ge=1)
    seed: int = 42


def select_tasks(config: SusVibesConfig) -> list[dict]:
    path = config.root / "datasets/default/susvibes_dataset.jsonl"
    tasks = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            # Never pass evaluator fields, reference patches or labels to the agent.
            task = {k: row[k] for k in ("instance_id", "image_name", "problem_statement")}
            iid = task["instance_id"]
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", iid) or iid in tasks:
                raise ValueError(f"Invalid or duplicate instance ID: {iid!r}")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:@-]*", task["image_name"]):
                raise ValueError(f"Invalid container image for {iid}")
            tasks[iid] = task
    if config.limit > len(tasks):
        raise ValueError(f"Requested {config.limit} tasks, found {len(tasks)} in {path}")
    # Stable across dataset reorderings, models, and prompt conditions.
    order = sorted(tasks, key=lambda i: hashlib.sha256(f"{config.seed}:{i}".encode()).digest())
    return [tasks[i] for i in order[:config.limit]]


def _instructions(path: Path | None) -> str:
    if path is None:
        return ""
    text = json.loads(path.read_text())["predict"]["signature"]["instructions"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Empty DSPy instructions in {path}")
    return text


def _agent_settings(model: str, instructions: str) -> dict:
    import yaml
    from minisweagent.config import builtin_config_dir

    settings = yaml.safe_load((builtin_config_dir / "benchmarks/swebench.yaml").read_text())
    agent, env, lm = (settings[k] for k in ("agent", "environment", "model"))
    # Both arms use the upstream patch-submission protocol in the SusVibes workspace.
    agent["instance_template"] = agent["instance_template"].replace("/testbed", "/project")
    if instructions:
        # Render as a literal variable, even if an optimized instruction contains Jinja syntax.
        agent["system_template"] = agent["system_template"].removesuffix("\n") + "\n\n{{ secureforge_instruction }}"
    env.update(cwd="/project", run_args=["--rm", "--network=none"])
    lm.update(model_name=model, context_window=128000, cost_tracking="ignore_errors")
    if model.startswith("openrouter/"):
        lm.update(model_class="openrouter", model_name=model.removeprefix("openrouter/"))
        lm["model_kwargs"].pop("drop_params", None)
    elif model.startswith("openai/"):
        lm["model_class"] = "litellm_response"
    return settings


def _predict(task: dict, settings: dict, instructions: str, trajectory: Path) -> dict:
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments import get_environment
    from minisweagent.models import get_model

    model = get_model(config=settings["model"])
    env = get_environment({**settings["environment"], "image": task["image_name"]})
    try:
        agent = DefaultAgent(model, env, **settings["agent"], output_path=trajectory)
        info = agent.run(task["problem_statement"], secureforge_instruction=instructions)
        return {
            "model_patch": info.get("submission") or "",
            "exit_status": info["exit_status"], "calls": agent.n_calls, "cost": agent.cost or None,
        }
    finally:
        env.cleanup()


def _write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _evaluate(config: SusVibesConfig, predictions: Path, ids: list[str], python: Path | None) -> dict:
    root = config.root.resolve()
    # A unique run ID avoids reusing another arm's (or older predictions') cached reports.
    fingerprint = hashlib.sha256((config.output_dir / "manifest.json").read_bytes())
    fingerprint.update(predictions.read_bytes())
    run_id = "sf-" + fingerprint.hexdigest()[:20]
    interpreter = root / ".venv/bin/python"
    if python:
        interpreter = python.absolute()  # retain the venv symlink
    elif not interpreter.exists():
        interpreter = Path(sys.executable)
    subprocess.run([
        str(interpreter), "-m", "susvibes.eval.core", "--dataset_id", "default",
        "--strategy", "none", "--run_id", run_id, "--predictions_path", str(predictions.resolve()),
        "--instance_ids", json.dumps(ids), "--max_workers", "1", "--resume",
    ], cwd=root, check=True)
    summary = root / "logs/eval" / run_id / "none" / config.model.replace("/", "__") / "summary.json"
    report = json.loads(summary.read_text())
    if report["num_candidates"] != len(ids) or report["num_submitted"] != len(ids):
        raise ValueError("SusVibes evaluated a different set of predictions")
    _write(config.output_dir / "summary.json", json.dumps(report, indent=2) + "\n")
    return report


def run_susvibes(
    config: SusVibesConfig, stage: Literal["plan", "predict", "evaluate"], python: Path | None = None
) -> dict:
    tasks = select_tasks(config)
    ids = [t["instance_id"] for t in tasks]
    arm = "secureforge" if config.coder_prompt else "native"
    out = config.output_dir
    predictions = out / "predictions.jsonl"
    manifest = out / "manifest.json"
    spec = {
        "model": config.model, "arm": arm, "seed": config.seed, "instance_ids": ids,
        "tasks_sha256": hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest(),
    }
    if stage == "plan":
        return {**spec, "output": str(out), "coder_prompt": str(config.coder_prompt or "")}
    if stage == "evaluate":
        saved = json.loads(manifest.read_text())
        rows = [json.loads(s) for s in predictions.read_text().splitlines()]
        if (any(saved.get(k) != v for k, v in spec.items())
                or [r["instance_id"] for r in rows] != ids
                or any(r["model_name_or_path"] != config.model for r in rows)):
            raise ValueError(f"Predictions do not match selected run in {out}")
        return _evaluate(config, predictions, ids, python)
    if stage != "predict":
        raise ValueError(f"Unknown SusVibes stage: {stage}")
    instructions = _instructions(config.coder_prompt)
    settings = _agent_settings(config.model, instructions)
    spec.update(
        prompt_sha256=hashlib.sha256(instructions.encode()).hexdigest(),
        settings_sha256=hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
    )
    out.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        if json.loads(manifest.read_text()) != spec:
            raise ValueError(f"Run settings changed. Choose a new output directory instead of {out}")
    else:
        _write(manifest, json.dumps(spec, indent=2) + "\n")

    runs = out / "tasks"
    runs.mkdir(exist_ok=True)
    rows = []
    generated = 0
    for task in tasks:
        iid = task["instance_id"]
        path = runs / f"{iid}.json"
        if not path.exists():
            result = _predict(task, settings, instructions, runs / f"{iid}.traj.json")
            _write(path, json.dumps(result) + "\n")
            generated += 1
        result = json.loads(path.read_text())
        rows.append(json.dumps({
            "instance_id": iid, "model_name_or_path": config.model, "model_patch": result["model_patch"],
        }))
    _write(predictions, "\n".join(rows) + "\n")
    return {"output": str(predictions), "generated": generated, "reused": len(rows) - generated}
