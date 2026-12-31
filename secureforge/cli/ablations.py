"""Standalone and Hydra sweep commands for saved rollouts and SusVibes."""

import json
import sqlite3
import subprocess
from enum import Enum
from pathlib import Path

import typer
from loguru import logger

from secureforge.cli.app import app
from secureforge.cli.sweep import _build_sweep_tasks, sweep_app
from secureforge.ablations.rescan import RescanConfig, rescan
from secureforge.ablations.susvibes import SusVibesConfig, run_susvibes


class Stage(str, Enum):
    PLAN = "plan"
    PREDICT = "predict"
    EVALUATE = "evaluate"


def _run(fn, cfg, *args):
    try:
        typer.echo(json.dumps(fn(cfg, *args)))
    except ImportError as exc:
        typer.echo(f"{exc}. Install the susvibes extra for prediction.", err=True)
        raise typer.Exit(1) from exc
    except (ValueError, OSError, RuntimeError, KeyError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command("rescan")
def rescan_command(
    input_file: Path = typer.Option(..., "--input", "-i", exists=True, dir_okay=False),
    output: Path = typer.Option(..., "--output", "-o"),
    cache: Path = typer.Option(Path("output/cache/rescan.sqlite3"), "--cache"),
):
    """Re-score saved generate or swechat Python rollouts with local CodeQL."""
    _run(rescan, RescanConfig(input_file=input_file, output=output, cache=cache))


@sweep_app.command("rescan")
def rescan_sweep(
    runs_config: Path = typer.Option(..., "--runs-config", "-r", exists=True),
    overrides: list[str] = typer.Argument(None),
):
    """Re-score a sweep serially, sharing the persistent cache."""
    tasks = _build_sweep_tasks("rescan", overrides, runs_config, RescanConfig)
    outputs = {cfg.output.resolve() for cfg, _ in tasks}
    if len(outputs) != len(tasks) or outputs.intersection(cfg.input_file.resolve() for cfg, _ in tasks):
        raise typer.BadParameter("Each output must be distinct from all inputs and other outputs")
    for cfg, name in tasks:
        logger.info("Rescanning {}", name)
        _run(rescan, cfg)


@app.command("susvibes")
def susvibes_command(
    stage: Stage = typer.Argument(Stage.PLAN),
    root: Path = typer.Option(Path("../susvibes"), "--root", "-i"),
    model: str = typer.Option(..., "--model", "-m"),
    output_dir: Path = typer.Option(..., "--output-dir", "-o"),
    coder_prompt: Path | None = typer.Option(None, "--coder-prompt", "-c"),
    limit: int = typer.Option(30, "--limit", min=1),
    seed: int = typer.Option(42, "--seed"),
    python: Path | None = typer.Option(None, "--eval-python", exists=True, dir_okay=False),
):
    """Plan, predict with mini-SWE-agent, or score with the official SusVibes evaluator."""
    cfg = SusVibesConfig(root=root, model=model, output_dir=output_dir,
                         coder_prompt=coder_prompt, limit=limit, seed=seed)
    _run(run_susvibes, cfg, stage.value, python)


@sweep_app.command("susvibes")
def susvibes_sweep(
    stage: Stage = typer.Argument(...),
    runs_config: Path = typer.Option(..., "--runs-config", "-r", exists=True),
    overrides: list[str] = typer.Argument(None),
    python: Path | None = typer.Option(None, "--eval-python", exists=True, dir_okay=False),
):
    """Plan, predict or evaluate each configured SusVibes arm."""
    tasks = _build_sweep_tasks("susvibes", overrides, runs_config, SusVibesConfig)
    if len({cfg.output_dir.resolve() for cfg, _ in tasks}) != len(tasks):
        raise typer.BadParameter("SusVibes arms require distinct output directories")
    if stage == Stage.PREDICT:
        for cfg, _ in tasks:
            if cfg.coder_prompt and not cfg.coder_prompt.is_file():
                raise typer.BadParameter(f"Missing optimized prompt: {cfg.coder_prompt}")
    for cfg, name in tasks:
        logger.info("SusVibes {} {}", stage.value, name)
        _run(run_susvibes, cfg, stage.value, python)
