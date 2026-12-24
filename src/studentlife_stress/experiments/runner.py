"""Shared CLI, explicit config and allowlisted train-only experiment routing."""
import argparse
from pathlib import Path
from threadpoolctl import threadpool_limits
from studentlife_stress.utils.hashing import hash_file, hash_tree
from studentlife_stress.utils.io import read_json, write_json
from studentlife_stress.data.load import load_training
from studentlife_stress.data.splits import bind_rebuilt
from .common import Run, load_config, merge, new_run_path, project_path


def execute(config, output=None):
    config = dict(config)
    mode = config.get("mode", "full")
    if mode not in {"full", "quick"}:
        raise ValueError("mode must be full or quick")
    if mode == "quick" and config["experiment"] != "week04":
        config = merge(config, config.get("quick", {}))
    protocol_path = project_path(config["protocol"])
    choices_path = project_path(config["choices"])
    if config["experiment"] == "week04":
        # Week4 keeps its entire data protocol even in quick mode; tiny data tests
        # exercise builders separately instead of silently changing labels/people.
        from .week04 import main
        raw = project_path(config["raw_dir"])
        out = Path(output) if output else project_path(config["output_dir"])
        inputs = {"raw/" + k: v for k, v in hash_tree(raw).items()}
        if not inputs:
            raise FileNotFoundError(f"No raw input files: {raw}")
        inputs.update(protocol=hash_file(protocol_path), choices=hash_file(choices_path))
        with Run(out, config, inputs) as run:
            if run.completed("preprocessing") is None:
                summary = main(raw, out)
                binding = bind_rebuilt(out, protocol_path, choices_path)
                artifacts = {p.name: hash_file(p) for p in out.iterdir() if p.is_file() and p.name not in {"run_manifest.json", "resolved_config.json"}}
                write_json(run.task_dir("preprocessing") / "exports.json", artifacts)
                run.finish("preprocessing", dict(summary=summary, binding=binding))
            else:
                exports = read_json(run.task_dir("preprocessing") / "exports.json")
                for name, expected in exports.items():
                    if hash_file(out / name) != expected:
                        raise ValueError(f"Week4 export changed: {name}")
        return out
    data = load_training(project_path(config["input_dir"]), protocol_path,
                         config.get("input_identity", "historical"), need_stress=config["experiment"] == "week05")
    X, meta, y, groups, protocol, stress, inputs = data
    inputs["choices"] = hash_file(choices_path)
    out = Path(output) if output else new_run_path(config["output_dir"], mode)
    with Run(out, config, inputs) as run, threadpool_limits(limits=config.get("threads", 1)):
        write_json(out / "frozen_folds.json", protocol)
        if config["experiment"] == "week05":
            from .week05 import run_baselines
            run_baselines(run, X, meta, y, groups, protocol["folds"], stress, config)
        elif config["experiment"] == "week06":
            from .week06 import run_toa
            run_toa(run, X, meta, y, protocol["folds"], read_json(choices_path), config)
        else:
            raise ValueError(f"Unknown experiment: {config['experiment']}")
    return out


def cli(expected_week):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["quick", "full"])
    parser.add_argument("--input", help="Explicit input directory; no automatic discovery")
    parser.add_argument("--identity", choices=["historical", "rebuilt"])
    parser.add_argument("--output", help="New output directory, or exact directory to resume")
    args = parser.parse_args()
    config = load_config(args.config)
    if config["experiment"] != expected_week:
        parser.error("Config experiment does not match this entry point")
    for field, value in [("mode", args.mode), ("input_dir", args.input), ("input_identity", args.identity)]:
        if value is not None:
            config[field] = value
    print("Output:", execute(config, project_path(args.output) if args.output else None))
