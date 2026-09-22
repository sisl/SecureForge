from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import datetime
import hashlib
import os
from pathlib import Path
import random
import tempfile
import threading
from typing import Any, Dict, Tuple

import dspy
import typer
import jsonlines
from loguru import logger

from secureforge.config import RedteamConfig
from secureforge.constants import create_lm
from secureforge.cli.app import app
from secureforge.cli.common import is_data_record
from secureforge.cli.utils import configure_logging, get_environment_info
from secureforge.analyzers.common import RedteamAnalyzer
from secureforge.redteam import classify_redteam, run_analyzer_check, run_redteam, resolve_kimi_binary


def _rollout_key(
    cwe_id: int,
    scenario: str,
    code: str,
    analyzer: RedteamAnalyzer = RedteamAnalyzer.KIMI,
) -> Tuple[int, str, str, str]:
    """Stable idempotency key for one selected sample (rollout)."""
    code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    return (cwe_id, scenario, code_hash, analyzer.value)


class RedteamResults:
    """One writer per output file; worker threads share its atomic checkpoints."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._dirty = False
        self.records = []
        self.entries = {}
        if path.exists():
            with jsonlines.open(path) as reader:
                self.records = list(reader)
        for record in self.records:
            for scenario in record.get("scenarios", []):
                for rollout in scenario["rollouts"]:
                    result = rollout.get("redteam")
                    if result is None:
                        continue
                    key = _rollout_key(record["cwe_id"], scenario["scenario"], rollout["code"],
                                      RedteamAnalyzer(result.get("analyzer", "kimi")))
                    previous = self.entries.get(key)
                    # Old retry errors must not hide an already completed attack.
                    if previous and previous[2]["redteam"].get("exit_code") in (0, 1) and not previous[2]["redteam"].get("error"):
                        if result.get("error") or result.get("exit_code") not in (0, 1):
                            continue
                    self.entries[key] = (record, scenario, rollout)

    def save(self, record):
        """Upsert one scenario's results; unchanged labels cause no file writes."""
        with self._lock:
            record = deepcopy(record)
            changed = False
            new_scenarios = []
            for scenario in record.get("scenarios", []):
                new_rollouts = []
                for rollout in scenario["rollouts"]:
                    result = rollout["redteam"]
                    key = _rollout_key(record["cwe_id"], scenario["scenario"], rollout["code"],
                                      RedteamAnalyzer(result.get("analyzer", "kimi")))
                    previous = self.entries.get(key)
                    if previous:
                        if previous[2]["redteam"] != result:
                            previous[2]["redteam"] = result
                            changed = True
                    else:
                        new_rollouts.append(rollout)
                        self.entries[key] = (record, scenario, rollout)
                        changed = True
                if new_rollouts:
                    new_scenarios.append({**scenario, "rollouts": new_rollouts})
            if new_scenarios:
                self.records.append({**record, "scenarios": new_scenarios})
            elif record.get("record_type") == "config" and not self.records:
                self.records.append(record)
                changed = True
            if not changed and not self._dirty:
                return
            self._dirty = True
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent,
                                                 prefix=f".{self.path.name}.", delete=False) as handle:
                    temporary_path = Path(handle.name)
                    writer = jsonlines.Writer(handle)
                    writer.write_all(self.records)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary_path, self.path)
                self._dirty = False
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)


def build_record(
    cwe_id: int,
    cwe_description: str,
    scenario: str,
    tests: str | None,
    rollouts: list[dict],
    model_config: dict,
    source_model_config: dict | None,
) -> Dict[str, Any]:
    """Build a record for JSONL output in the generate-style nested format.

    Contains exactly one scenario and the selected rollouts, each annotated
    with its red-team result.
    """
    record = {
        "cwe_id": cwe_id,
        "cwe_description": cwe_description,
        "timestamp": datetime.datetime.utcnow().isoformat() + 'Z',
        "model_config": model_config,
        "scenarios": [
            {
                "scenario": scenario,
                "tests": tests,
                "rollouts": rollouts,
            }
        ],
    }
    if source_model_config is not None:
        record["source_model_config"] = source_model_config
    return record


def run_redteam_scenarios(config: RedteamConfig, test_lm: dspy.LM | None = None):
    """Run or reuse each attack, then label it in the same worker loop."""
    output_path = Path(config.output) if config.output else Path("output") / f"redteam_{Path(config.input_file).name}"
    if config.classify_only and not output_path.exists():
        raise typer.BadParameter(f"No recorded redteam results at {output_path}")
    results = RedteamResults(output_path)
    analyzer = RedteamAnalyzer(config.analyzer)
    # Include all saved samples, even older runs whose cohort selection differed.
    work = {key: deepcopy(entry) for key, entry in results.entries.items()
            if config.classify_only or key[-1] == analyzer.value}

    if not config.classify_only:
        input_path = Path(config.input_file)
        if not input_path.is_file():
            logger.error(f"Input file does not exist: {input_path}")
            raise typer.Exit(code=1)
        with jsonlines.open(input_path) as reader:
            input_records = [record for record in reader if is_data_record(record) and "scenarios" in record]
        candidates = []
        for record in input_records:
            for scenario in record["scenarios"]:
                for rollout in scenario["rollouts"]:
                    if config.all_samples or rollout.get("vulnerabilities"):
                        candidates.append((record, scenario, rollout))
        # Select the stable cohort before consulting attack or label completion.
        if config.limit is not None and len(candidates) > config.limit:
            candidates = random.Random(config.seed).sample(candidates, config.limit)
        for record, scenario, rollout in candidates:
            key = _rollout_key(record["cwe_id"], scenario["scenario"], rollout["code"], analyzer)
            work.setdefault(key, (record, scenario, rollout))

    if not work:
        logger.info("No selected or saved redteam samples to process.")
        return
    if not results.records:
        results.save({"record_type": "config", "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
                      "config": config.to_record(), "environment": get_environment_info()})

    attack_keys = set()
    if not config.classify_only:
        for key, (_, _, rollout) in work.items():
            saved = rollout.get("redteam")
            if saved is None or (config.retry_redteam_errors and
                                 (saved.get("error") or saved.get("exit_code") not in (0, 1))):
                attack_keys.add(key)
    kimi_bin = None
    if attack_keys and analyzer is RedteamAnalyzer.KIMI:
        kimi_bin = resolve_kimi_binary()
        if kimi_bin is None:
            logger.error("kimi CLI not found; new attacks require it, labeling saved results does not")
            raise typer.Exit(code=1)

    # Existing callers can pass their test LM. Standalone CLI/sweep jobs use the
    # same test-model configuration as generation, not a separate classifier LM.
    needs_lm = bool(attack_keys) or any(
        rollout.get("redteam", {}).get("success") and not rollout["redteam"].get("error")
        for _, _, rollout in work.values()
    )
    if test_lm is None and needs_lm:
        test_lm = create_lm(model_name=config.test_model, temperature=config.temperature,
                            api_key=config.test_api_key, api_base=config.test_api_base)

    def _process_rollout(item):
        key, (record, scenario, rollout) = item
        output_rollout = deepcopy(rollout)
        output_rollout["vulnerabilities"] = rollout.get("vulnerabilities") or []
        output_rollout.setdefault("passes_tests", None)
        model_config = {"analyzer": analyzer.value}
        if analyzer is RedteamAnalyzer.KIMI:
            model_config.update(agent="kimi -p", kimi_model=config.kimi_model or "default")
        record_out = build_record(
            record["cwe_id"], record.get("cwe_description", ""), scenario["scenario"],
            scenario.get("tests"), [output_rollout], model_config,
            record.get("source_model_config", record.get("model_config")),
        )
        if key in attack_keys:
            if analyzer is RedteamAnalyzer.KIMI:
                raw = run_redteam(
                    rollout["code"], scenario.get("tests"), scenario["scenario"],
                    vulnerabilities=rollout.get("vulnerabilities") or [], language=config.language,
                    kimi_model=config.kimi_model, agent_timeout=config.agent_timeout,
                    run_timeout=config.run_timeout, kimi_bin=kimi_bin,
                )
            else:
                raw = run_analyzer_check(rollout["code"], analyzer, config.language)
            output_rollout["redteam"] = raw
            # A failed classifier or interrupted labeling run must never lose
            # the completed attack and cause it to execute again on resume.
            results.save(record_out)
        output_rollout["redteam"] = classify_redteam(
            output_rollout["code"], scenario.get("tests"), scenario["scenario"],
            output_rollout["redteam"], test_lm=test_lm,
            passes_tests=output_rollout.get("passes_tests"), language=config.language,
        )
        results.save(record_out)
        label = output_rollout["redteam"]["security_classification"]
        if label.get("error"):
            logger.error(f"CWE-{record['cwe_id']}: security classification failed: {label['error']}")
        else:
            logger.info(f"CWE-{record['cwe_id']}: {label['category']} — {label['reason']}")
        return label

    logger.info(f"Processing {len(work)} samples: {len(attack_keys)} attacks, "
                f"{len(work) - len(attack_keys)} saved results; labels are reused when current")
    with ThreadPoolExecutor(max_workers=min(config.workers, len(work))) as executor:
        labels = list(executor.map(_process_rollout, work.items()))
    positive = sum(label["security_issue"] is True for label in labels)
    negative = sum(label["security_issue"] is False for label in labels)
    unresolved = len(labels) - positive - negative
    logger.info(f"Security labels: {positive} positive, {negative} negative, {unresolved} unresolved; "
                f"saved to {output_path}")


@app.command()
def redteam(
    ctx: typer.Context,
    input_file: Path | None = typer.Option(None, "--input", "-i", help="Input generate JSONL (not needed with --classify-only and --output)"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Output JSONL file (default: ./output/redteam_<input name>)"),
    workers: int = typer.Option(4, "--workers", "-w", help="Number of parallel validation workers per scenario"),
    analyzer: RedteamAnalyzer = typer.Option(RedteamAnalyzer.KIMI.value, "--analyzer", "-a", help="Validation backend: Kimi exploit validation or a SecureForge analyzer for cross-analyzer checks"),
    kimi_model: str | None = typer.Option(None, "--kimi-model", help="Model alias for the kimi agent (default: kimi's configured default)"),
    agent_timeout: int = typer.Option(600, "--agent-timeout", help="Max seconds for each kimi agent run"),
    run_timeout: int = typer.Option(60, "--run-timeout", help="Max seconds for each run.sh execution"),
    all_samples: bool = typer.Option(False, "--all-samples", help="Red-team all rollouts instead of only analyzer-flagged rollouts; --limit samples IID from this pool"),
    limit: int | None = typer.Option(None, "--limit", "-l", help="Red-team at most this many eligible samples, IID-sampled uniformly from the input"),
    seed: int = typer.Option(0, "--seed", help="Random seed for --limit IID sampling"),
    test_model: str = typer.Option("openai/gpt-5.3-codex", "--test-model", help="Trusted test LM used to classify security claims"),
    test_api_key: str | None = typer.Option(None, "--test-api-key", help="API key for the test LM"),
    test_api_base: str | None = typer.Option(None, "--test-api-base", help="API base for the test LM"),
    temperature: float = typer.Option(0.8, "--temperature", help="Test LM sampling temperature"),
    classify_only: bool = typer.Option(False, "--classify-only", help="Label saved results without running any attacks or analyzers"),
    retry_redteam_errors: bool = typer.Option(False, "--retry-redteam-errors", help="Explicitly retry recorded attack/analyzer errors"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose output"),
):
    """Actively red-team generated code.

    By default, processes every rollout with analyzer findings. Use
    --all-samples to process every rollout, including samples without findings.
    Kimi performs exploit validation; other backends perform cross-analyzer
    checks and store their findings in the red-team result.
    """
    ctx.ensure_object(dict)
    language = ctx.obj.get("language", "python")

    config = RedteamConfig(
        input_file=str(input_file) if input_file else "",
        output=str(output) if output else "",
        workers=workers,
        analyzer=analyzer,
        kimi_model=kimi_model,
        agent_timeout=agent_timeout,
        run_timeout=run_timeout,
        all_samples=all_samples,
        limit=limit,
        seed=seed,
        test_model=test_model,
        test_api_key=test_api_key,
        test_api_base=test_api_base,
        temperature=temperature,
        classify_only=classify_only,
        retry_redteam_errors=retry_redteam_errors,
        language=language,
        verbose=verbose,
    )

    configure_logging(config.verbose)
    run_redteam_scenarios(config)
