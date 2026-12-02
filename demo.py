"""Run source-only selection on a bundled or user-supplied cached trajectory."""
from pathlib import Path
import argparse
import json
import numpy as np
from src.etma_sr import load_config, load_source, select_checkpoint, DEFAULT_CONFIG
from src.baselines import select_baselines, load_archived_selections, XBD_METHODS

HERE = Path(__file__).resolve().parent


def check_expected(actual,expected):
    """Compare choices and internal diagnostics to independently archived outputs."""
    for key in ("candidate_updates","candidate_indices","votes","initial_role","flags","selected_role","selected_update"):
        if actual["etma_sr"][key] != expected["etma_sr"][key]:
            raise AssertionError(f"ETMA-SR archived mismatch: {key}")
    for key in ("risk_margins","unified_risk","mature_target_level","aug_damaged_tail_slopes","negative_background_damaged_fpr"):
        a,b = actual["etma_sr"][key],expected["etma_sr"][key]
        if isinstance(a,dict): a,b = list(a.values()),[b[k] for k in a]
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-9,err_msg=key)
    for name,record in expected["baselines"].items():
        if actual["baselines"][name]["selected_update"] != record["selected_update"]:
            raise AssertionError(f"Archived baseline mismatch: {name}")


def run_demo(source_path, config_path, archive_path=None):
    cfg = load_config(config_path)
    source = load_source(source_path,cfg)
    archive = load_archived_selections(archive_path,source) if archive_path else None
    methods = XBD_METHODS if source.metadata.get("dataset") == "xBD-S12" else None
    baselines = select_baselines(source,cfg,archived=archive,methods=methods)
    decision = select_checkpoint(source,cfg)
    return {"schema":"etma-sr-selection-v1","run":source.metadata,
            "target_used_for_selection":False,"config":cfg,"paper_defaults":cfg==DEFAULT_CONFIG,
            "etma_sr":decision,"baselines":baselines}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=HERE/"data/source_examples/bright_source.json")
    p.add_argument("--config",type=Path,default=HERE/"configs/config.yaml")
    p.add_argument("--archived",type=Path,help="Archived selections for EventRank, LOEO-Vote, Plateau5")
    p.add_argument("--expected",type=Path,help="Compare with independent archived decisions")
    p.add_argument("--output",type=Path,help="Save selection JSON; optional")
    a = p.parse_args()
    default_input = (HERE/"data/source_examples/bright_source.json").resolve()
    archive = a.archived
    expected = a.expected
    if a.input.resolve() == default_input:
        if archive is None: archive = HERE/"data/archived_selections/archived_baselines.json"
        if expected is None: expected = HERE/"data/source_examples/bright_expected.json"
    result = run_demo(a.input,a.config,archive)
    if expected:
        check_expected(result,json.loads(expected.read_text(encoding="utf-8")))
        print("PASS: selections and diagnostics match the archived reference.")
    print("ETMA-SR candidates:",result["etma_sr"]["candidate_updates"])
    print("ETMA-SR selected:",result["etma_sr"]["selected_role"],result["etma_sr"]["selected_update"])
    for name,value in result["baselines"].items():
        print(f"{name}: {value['selected_update']} ({value['mode']})")
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print("Saved:",a.output)


if __name__ == "__main__":
    main()
