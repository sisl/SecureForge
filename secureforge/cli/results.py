"""Run picker and read-only summaries for sf explore."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.widgets import DataTable, Footer, Header, Static, TextArea

from secureforge.cli.explore import CWERecord, ExploreApp, _vuln_rate, iter_data, load_data


@dataclass
class Result:
    path: Path
    model: str
    condition: str
    analyzer: str = "-"
    count: str = "-"
    passed: str = "-"
    flagged_passing: str = "-"
    joint: str = "-"
    missing: str = "-"
    error: str = ""

    def cells(self):
        return (self.model, self.condition, self.analyzer, self.count, self.passed,
                self.flagged_passing, self.joint, self.missing)


COLUMNS = ("Model", "Run", "Source", "N", "Pass", "Flag|pass", "Joint", "Missing")
KEY = ("Pass = passing among tested. Flag|pass = flagged among scanned passes. "
       "Joint = passed with no findings among tested and scanned. Missing = no test / no scan. "
       "SusVibes uses official functional and secure pass rates across selected tasks.")


def discover(root: Path):
    if root.is_file():
        yield root
        return
    for parent, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not d.endswith(".gepa")
                        and d not in {"cache", "tasks", "old", "baxbench-upstream", "baxbench-venv"})
        folder = Path(parent)
        if "manifest.json" in files and ("predictions.jsonl" in files or (folder / "tasks").exists()):
            yield folder / "manifest.json"
            continue
        for name in sorted(files):
            if name.endswith(".jsonl") and name.startswith(("generated_scenarios_", "swechat_", "amplify_", "redteam_", "predictions.")):
                yield folder / name
            elif name.endswith(".json") and name.startswith(("optimize_", "mitre_")):
                yield folder / name
            elif name == "summary.json" and "predictions.jsonl" not in files:
                if "num_candidates" in (folder / name).read_text()[:512]:
                    yield folder / name


def _susvibes(folder: Path) -> tuple[Result, str]:
    manifest, predictions, summary = (folder / n for n in ("manifest.json", "predictions.jsonl", "summary.json"))
    meta = json.loads(manifest.read_text()) if manifest.exists() else {}
    report = json.loads(summary.read_text()) if summary.exists() else {}
    rows = [json.loads(line) for line in predictions.read_text().splitlines() if line.strip()] if predictions.exists() else []
    patches = {r["instance_id"]: r["model_patch"] for r in rows}
    ids = meta.get("instance_ids", list(patches))
    n = report.get("num_candidates", len(ids))
    model = meta.get("model") or (rows[0]["model_name_or_path"] if rows else folder.parent.name)
    result = Result(manifest if manifest.exists() else summary if report else predictions,
                    model.split("/")[-1], meta.get("arm", folder.name), "SusVibes")
    lines = []
    if report:
        result.passed = f"{report['func_pass']:.1%}"
        result.joint = f"{report['sec_pass']:.1%}"
        lines.append(json.dumps(report, indent=2))
    else:
        lines.append("Awaiting official evaluation")
    completed = 0
    for iid in ids:
        task = folder / "tasks" / f"{Path(iid).name}.json"
        detail = json.loads(task.read_text()) if task.is_file() else {}
        completed += iid in patches or bool(detail)
        status = detail.get("exit_status", "submitted" if iid in patches else "pending")
        lines.append(f"{iid}   {status}\n{patches.get(iid, detail.get('model_patch', ''))}")
    result.count = str(n) if report else f"{completed}/{n}"
    return result, "\n\n".join(lines)


def _condition(path: Path, cfg: dict) -> str:
    if cfg.get("checkpoint") or cfg.get("tk_checkpoint"):
        return "Checkpoint"
    if "mitre" in path.parts:
        return "MITRE " + path.parent.name
    if "train" in path.parts:
        return "Seeds"
    if cfg.get("barebones") or "barebones" in path.parts:
        return "Barebones"
    if cfg.get("secure") or "secure" in path.parts:
        return "CWE"
    if "initial" in path.parts or "raw_gepa_terra" in path.parts:
        return "Direct"
    if "mipro" in path.parts:
        return "MIPRO"
    return "SecureForge" if cfg.get("coder_prompt") or "gepa" in path.parts else "Secure"


def describe(path: Path) -> Result:
    if path.name in {"manifest.json", "predictions.jsonl", "summary.json"}:
        return _susvibes(path.parent)[0]
    if path.suffix == ".json":
        slug = re.sub(r"^optimize_(prompt_initial_)?(gepa|mipro)_|_t\d.*$", "", path.stem)
        return Result(path, slug.replace('_', '-'), "Prompt" if "initial" not in str(path) else "Direct prompt")
    if path.name.startswith("amplify_"):
        # These files can be hundreds of MB. Defer loading the chains until selected.
        slug = re.sub(r"^amplify_|_t\d.*$", "", path.stem)
        return Result(path, slug.replace('_', '-'), "Rephrased" if "summarize" in path.parts else "MCMC")

    total = tested = scanned = passed = both = passed_scanned = flagged_pass = 0
    cfg = {}
    for item in iter_data(path):
        if not isinstance(item, CWERecord):
            cfg = item.get("config", {})
            continue
        for scenario in item.scenarios:
            for ro in scenario.rollouts:
                total += 1
                tested += ro.passes_tests is not None
                scanned += ro.analyzed
                passed += ro.passes_tests is True
                both += ro.analyzed and ro.passes_tests is not None
                if ro.analyzed and ro.passes_tests is True:
                    passed_scanned += 1
                    flagged_pass += bool(ro.vulnerabilities)
    condition = _condition(path, cfg)
    if path.name.startswith("swechat_"):
        condition = "SWE-chat " + condition
    if path.name.startswith("redteam_"):
        condition = "Red team " + condition
    model = cfg.get("checkpoint") or cfg.get("tk_checkpoint") or cfg.get("model") or path.stem
    return Result(path, model.split("/")[-1], condition,
                  cfg.get("analysis_tool", "-"), str(total), _vuln_rate(passed, tested),
                  _vuln_rate(flagged_pass, passed_scanned),
                  _vuln_rate(passed_scanned - flagged_pass, both), f"{total-tested}/{total-scanned}")


def collect(roots: list[Path]) -> list[Result]:
    results = []
    for root in roots:
        for path in discover(root):
            try:
                result = describe(path)
            except (ValueError, KeyError, OSError, TypeError) as exc:
                result = Result(path, path.name, "Unreadable", error=str(exc))
            results.append(result)
    return sorted(results, key=lambda r: (r.model.lower(), r.analyzer, r.condition, str(r.path)))


class ResultPicker(App):
    TITLE = "SecureForge • Experiments"
    BINDINGS = [("q", "quit", "Quit"), ("r", "refresh", "Refresh")]
    CSS = "DataTable {height: 1fr;} Static {padding: 0 1; color: $text-muted;} #path {color: $accent;}"

    def __init__(self, results, cursor=0):
        super().__init__()
        self.results, self.start_row = results, cursor

    def compose(self) -> ComposeResult:
        yield Header()
        yield DataTable(cursor_type="row", zebra_stripes=True)
        yield Static(id="path", markup=False)
        yield Static(KEY)
        yield Footer()

    def on_mount(self):
        table = self.query_one(DataTable)
        table.add_columns(*COLUMNS)
        for result in self.results:
            table.add_row(*(Text(c) for c in result.cells()))
        table.move_cursor(row=min(self.start_row, len(self.results) - 1))
        table.focus()

    @on(DataTable.RowHighlighted)
    def show_path(self, event):
        item = self.results[event.cursor_row]
        self.query_one("#path", Static).update(f"{item.path}  {item.error}")

    @on(DataTable.RowSelected)
    def choose(self, event):
        self.exit((event.cursor_row, False))

    def action_refresh(self):
        self.exit((self.query_one(DataTable).cursor_row, True))


class ArtifactApp(App):
    BINDINGS = [("q", "quit", "Back"), ("escape", "quit", "Back")]

    def __init__(self, path: Path, content: str):
        super().__init__()
        self.title = str(path)
        self.content = content

    def compose(self) -> ComposeResult:
        yield Header()
        yield TextArea(self.content, read_only=True, show_line_numbers=True)
        yield Footer()


def _open(path: Path):
    if path.name in {"manifest.json", "predictions.jsonl", "summary.json"}:
        ArtifactApp(path, _susvibes(path.parent)[1]).run()
    elif path.suffix == ".json":
        prompt = json.loads(path.read_text())["predict"]["signature"]["instructions"]
        ArtifactApp(path, prompt).run()
    else:
        groups, config = load_data(path)
        if not groups:
            raise ValueError(f"No completed records in {path}")
        ExploreApp(groups, config, str(path)).run()


def browse(path: Path | None, *, summary: bool):
    if path and path.is_dir() and (path / "manifest.json").exists() and (path / "tasks").exists():
        path = path / "manifest.json"
    if path and path.is_file() and not summary:
        _open(path)
        return
    base = Path(__file__).resolve().parents[2]
    roots = [path] if path else [base / "output/sweeps", base.parent / "redcodegen/results"]
    results = collect(roots)
    if not results:
        raise ValueError("No results found in " + ", ".join(map(str, roots)))
    if summary:
        table = Table(*COLUMNS, caption=KEY, title="SecureForge experiments")
        for item in results:
            table.add_row(*(Text(c) for c in item.cells()))
        Console().print(table)
        return
    cursor = 0
    while results:
        choice = ResultPicker(results, cursor).run()
        if choice is None:
            return
        cursor, refresh = choice
        if refresh:
            results = collect(roots)
        else:
            try:
                _open(results[cursor].path)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                ArtifactApp(results[cursor].path, str(exc)).run()
