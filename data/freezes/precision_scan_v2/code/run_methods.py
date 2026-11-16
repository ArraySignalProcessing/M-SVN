"""Run selected methods on the same saved observations, with immutable records."""
import argparse
import json
from pathlib import Path
import numpy as np
from models import (ROOT, DEFAULT_CONFIG, BearingModel, read_config, config_id, file_hash,
                    runtime_manifest, write_json, Progress, observation_paths,
                    validate_observation_lineage, check_frozen_runtime, validate_result_lineage)
from methods import run_method


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--methods", nargs="+", choices=["ml_fim", "cpa", "svn"])
    parser.add_argument("--limit", type=int, help="First N records only; exploratory subset, not a full run")
    args = parser.parse_args()
    config = read_config(args.config)
    selected = args.methods or config["methods"]
    obs_root, obs_path = observation_paths(config)
    manifest = json.loads((obs_root / "manifest.json").read_text())
    observation_hash = file_hash(obs_path)
    validate_observation_lineage(config, manifest, observation_hash)
    # NpzFile does not cache arrays. Load each needed input once, not once per
    # method call; truth and standardized noise are not passed to estimators.
    with np.load(obs_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in (
            "observations", "covariances", "stations_m", "rotations",
            "seeds", "cases", "trials")}
    count = len(data["observations"])
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        count = min(count, args.limit)
    runtime = check_frozen_runtime(config, args.config)
    result_root = ROOT / "data" / "results" / config["run_name"]
    result_root.mkdir(parents=True, exist_ok=True)
    lineage = {"config_id": config_id(config), "config": config,
               "observation_sha256": manifest["observation_sha256"], "runtime": runtime,
               "observation_source": config.get("observation_source"),
               "freeze_manifest": config.get("freeze_manifest")}
    lineage_path = result_root / "manifest.json"
    if lineage_path.exists():
        existing = json.loads(lineage_path.read_text())
        mode = validate_result_lineage(config, existing, runtime)
        if mode == 'layout_migrated':
            expected = len(data['observations'])
            if any(sum(1 for _ in (result_root/m).glob('*.json')) != expected for m in config['methods']):
                raise ValueError('Migrated historical run is incomplete; appending mixed code versions is forbidden')
    else:
        write_json(lineage_path, lineage)
    total = count*len(selected)
    outer = Progress("run methods")
    outer.update(0, total)
    done = success = failed = skipped = 0
    for index in range(count):
        for name in selected:
            directory = result_root / name
            directory.mkdir(exist_ok=True)
            stem = f"{index:06d}"
            record_path, array_path = directory / f"{stem}.json", directory / f"{stem}.npz"
            if record_path.exists():
                old = json.loads(record_path.read_text())
                expected_seed = data["seeds"][index].tolist()
                expected_seed[-1] = config["methods"].index(name)+1
                if (old["index"] != index or old["method"] != name
                        or old["case"] != str(data["cases"][index])
                        or old["trial"] != int(data["trials"][index]) or old["seed"] != expected_seed
                        or file_hash(array_path) != old["array_sha256"]):
                    raise ValueError(f"Existing result integrity failure: {record_path}")
                skipped += 1
                done += 1
                outer.update(done, total, f"ok={success} failed={failed} existing={skipped}")
                continue
            if array_path.exists():
                raise FileExistsError(f"Partial result exists; inspect before rerunning: {array_path}")
            model = BearingModel(data["stations_m"], data["covariances"][index],
                                 data["observations"][index], data["rotations"])
            # Truth is deliberately not passed to any algorithm.
            method_index = config["methods"].index(name)+1
            seed = data["seeds"][index].tolist()
            seed[-1] = method_index
            rng = np.random.default_rng(np.random.SeedSequence(seed))
            inner = Progress(f"{name} record={index}", parent=outer)
            result = run_method(name, model, config, rng, inner.update if name == "svn" else None)
            arrays = {key: result[key] for key in ("mean", "covariance") if key in result}
            storage = config.get("storage", {})
            if storage.get("save_initial_particles", True) and "initial_particles" in result:
                arrays["initial_particles"] = result["initial_particles"]
            if "history" in result:
                if storage.get("save_history", True):
                    arrays["history"] = result["history"]
                if storage.get("save_terminal_particles", False):
                    arrays["terminal_particles"] = result["history"][-1]
            with array_path.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
            record = {"index": index, "case": str(data["cases"][index]),
                      "trial": int(data["trials"][index]), "method": name, "seed": seed,
                      "success": result["success"], "error": result["error"],
                      "elapsed_s": result["elapsed_s"], "diagnostics": result["diagnostics"],
                      "array_sha256": file_hash(array_path)}
            write_json(record_path, record)
            success += int(result["success"])
            failed += int(not result["success"])
            done += 1
            outer.update(done, total,
                         f"ok={success} failed={failed} existing={skipped} "
                         f"case={data['cases'][index]} trial={int(data['trials'][index])+1}")
    print(f"Results: {result_root}; new_ok={success}, new_failed={failed}, existing={skipped}", flush=True)


if __name__ == "__main__":
    main()
