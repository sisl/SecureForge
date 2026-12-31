"""Compose the takeover configs locally without dispatching any jobs."""

from pathlib import Path

from secureforge.cli.sweep import _auto_output_path, _build_sweep_tasks
from secureforge.config import AmplifyConfig, GenerateConfig, OptimizeConfig
from secureforge.ablations.rescan import RescanConfig
from secureforge.ablations.susvibes import SusVibesConfig


def test_configs_connect(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-oai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-or")
    acl = Path("../redcodegen/results/acl")

    def configs(name, base="experiment", schema=GenerateConfig):
        path = Path("config/acl") / f"{name}.yaml"
        return [cfg for cfg, _ in _build_sweep_tasks(base, [], path, schema)]

    def filenames(name):
        return [Path(cfg.output_dir) / f"generated_scenarios_{cfg.model.split('/')[-1].replace('-', '_')}_t1p0_n10_k10.jsonl"
                for cfg in configs(name)]

    training = filenames("main/train")
    direct = configs("direct/optimize", "optimize", OptimizeConfig)
    amplify = configs("main/amplify", "amplify", AmplifyConfig)
    main = configs("main/optimize", "optimize", OptimizeConfig)
    assert [Path(c.input_file) for c in direct] == training == [Path(c.input_file) for c in amplify]
    assert [c.input_file for c in main] == [_auto_output_path(str(acl), "amplify", c.model, c.temperature)
                                             for c in amplify]
    assert amplify[1].api_key == "offline-or" and amplify[1].test_api_key == "offline-oai"
    assert [c.output for c in main] == [c.coder_prompt for c in configs("main/evaluate")]
    assert [c.output for c in direct] == [c.coder_prompt for c in configs("direct/evaluate")]
    assert all(c.barebones for c in configs("main/barebones"))
    assert all(c.secure for c in configs("main/cwe"))
    assert all(not c.secure and not c.barebones for c in configs("main/secure"))
    for variant in ("full", "mitigations"):
        assert configs(f"mitre/{variant}")[0].coder_prompt.endswith(f"mitre_{variant}.json")
    assert len(configs("swechat/secure")) == len(configs("swechat/gepa")) == 3
    scans = configs("rescan/main", "rescan", RescanConfig)
    assert {c.input_file for c in scans} == set(filenames("main/secure") + filenames("main/evaluate"))
    assert all(c.output.is_relative_to(acl / "codeql") for c in scans)
    assert len(configs("rescan/legacy", "rescan", RescanConfig)) == 4
    paired = configs("susvibes/paired", "susvibes", SusVibesConfig)
    assert [str(c.coder_prompt) for c in paired if c.coder_prompt] == [c.output for c in main]
