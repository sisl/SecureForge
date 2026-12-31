"""Re-score saved Python rollouts with the locally installed CodeQL suite."""

import hashlib
import json
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import yaml
from pydantic import BaseModel, ConfigDict

from secureforge.analyzers.codeql import _find_codeql, _run_codeql_analysis
from secureforge.language import get_language_config


class RescanConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_file: Path
    output: Path
    cache: Path = Path("output/cache/rescan.sqlite3")


def local_suite() -> tuple[Path, dict]:
    """Pin the same default suite as generate, without resolving anything online."""
    binary = _find_codeql()
    version = json.loads(subprocess.check_output([binary, "version", "--format=json"]))
    packs = json.loads(subprocess.check_output([binary, "resolve", "qlpacks", "--format=json"]))
    name = get_language_config("python").codeql_queries
    if not packs.get(name):
        raise RuntimeError(f"Install {name} locally before rescanning.")
    root = Path(packs[name][0])
    manifest = yaml.safe_load((root / "qlpack.yml").read_text())
    suite = root / manifest["defaultSuiteFile"]
    if not suite.is_file():
        raise FileNotFoundError(suite)
    # Include the installed rules, libraries and lockfile, even for a locally edited pack.
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix in {".ql", ".qll", ".qls", ".yml", ".yaml", ".json"} and path.is_file():
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return suite, {
        "analyzer": "codeql", "version": version["version"], "language": "python",
        "pack": name, "pack_version": str(manifest["version"]),
        "suite": manifest["defaultSuiteFile"], "rules_sha256": digest.hexdigest(),
    }


def scan(code: str, suite: Path) -> list[dict]:
    with TemporaryDirectory(prefix="sf_rescan_") as tmp:
        work = Path(tmp)
        source = work / "src"
        source.mkdir()
        (source / "program.py").write_text(code, encoding="utf-8")
        return _run_codeql_analysis(source, work, "python", local_suite=suite)


def rescan(config: RescanConfig) -> dict:
    """Commit each successful scan, but only publish a complete, plot-ready JSONL."""
    source, output, cache = config.input_file, config.output, config.cache
    paths = [source, output, cache]
    if len({p.resolve() for p in paths}) != len(paths) or any(
        a.exists() and b.exists() and a.samefile(b)
        for i, a in enumerate(paths) for b in paths[i + 1:]
    ):
        raise ValueError("Input, output and cache must be separate files")
    if not source.is_file():
        raise FileNotFoundError(source)
    suite, meta = local_suite()
    namespace = json.dumps(meta, sort_keys=True).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    hits = scans = 0
    with closing(sqlite3.connect(cache, timeout=60)) as db, NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    ) as dest:
        tmp = Path(dest.name)
        try:
            db.execute("CREATE TABLE IF NOT EXISTS scans (key TEXT PRIMARY KEY, findings TEXT NOT NULL)")
            with source.open(encoding="utf-8") as stream:
                for line_no, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("record_type") == "config":
                        cfg = row["config"]
                        if cfg.get("language", "python").lower() != "python":
                            raise ValueError("Rescan currently supports Python rollouts only")
                        row["rescan"] = {**meta, "source": str(source), "original_analyzer": cfg.get("analysis_tool")}
                        cfg["analysis_tool"] = "codeql"
                    else:
                        # sf generate nests rollouts under scenarios. sf swechat puts them on the task.
                        for group in row.get("scenarios", [row]):
                            if "rollouts" not in group:
                                raise ValueError(f"{source}:{line_no}: expected generate or swechat rollouts")
                            for rollout in group["rollouts"]:
                                code = rollout["code"]
                                key = hashlib.sha256(namespace + b"\0" + code.encode()).hexdigest()
                                cached = db.execute("SELECT findings FROM scans WHERE key=?", (key,)).fetchone()
                                if cached is None:
                                    findings = scan(code, suite)
                                    with db:
                                        db.execute("INSERT OR IGNORE INTO scans VALUES (?,?)", (key, json.dumps(findings)))
                                    scans += 1
                                else:
                                    findings = json.loads(cached[0])
                                    hits += 1
                                rollout["vulnerabilities"] = findings
                    dest.write(json.dumps(row, ensure_ascii=False) + "\n")
            if hits + scans == 0:
                raise ValueError(f"No rollouts found in {source}")
            dest.close()
            tmp.replace(output)
        finally:
            tmp.unlink(missing_ok=True)
    return {"output": str(output), "scans": scans, "cache_hits": hits}
