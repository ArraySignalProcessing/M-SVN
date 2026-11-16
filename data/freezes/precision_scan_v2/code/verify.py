"""Validate frozen sources, paired inputs, completed outputs, and optional SVN regressions."""
import argparse
from datetime import datetime, timezone
import numpy as np
from models import (ROOT, DEFAULT_CONFIG, BearingModel, Progress, read_config, config_id,
                    file_hash, write_json, observation_paths, validate_observation_lineage,
                    check_frozen_runtime, validate_result_lineage, experiment_cases,
                    observation_seed, wrap_angle)
from methods import run_method


def verify_inputs(config, data):
    expanded = list(experiment_cases(config))
    count = config["trials_per_case"]
    total = len(expanded)*count
    if len(data["observations"]) != total:
        raise ValueError("Observation count differs from protocol")
    if (not np.array_equal(data["stations_m"], config["station_positions_m"])
            or not np.array_equal(data["rotations"], config["station_rotations"])):
        raise ValueError("Observation geometry differs from protocol")
    if data["standard_normal_noise"].shape != (total, len(data["stations_m"]), 2):
        raise ValueError("Standardized noise shape mismatch")
    paired = config.get("design", {}).get("paired_across_precision", False)
    reference_noise = data["standard_normal_noise"][:count]
    progress = Progress("input/source checks")
    progress.update(0, len(expanded))
    maximum_error = 0.
    for case_index, (name, truth, covariance) in enumerate(expanded):
        indices = slice(case_index*count, (case_index+1)*count)
        if (not np.all(data["cases"][indices] == name)
                or not np.array_equal(data["trials"][indices], np.arange(count))
                or not np.array_equal(data["truth_m"][indices], np.tile(truth, (count, 1)))
                or not np.array_equal(data["covariances"][indices],
                                      np.tile(covariance, (count, 1, 1, 1)))):
            raise ValueError("Input case identity or covariance mismatch: "+name)
        seeds = np.array([observation_seed(config, case_index, k) for k in range(count)])
        if not np.array_equal(data["seeds"][indices], seeds):
            raise ValueError("Observation seed mismatch: "+name)
        noise = data["standard_normal_noise"][indices]
        if paired and not np.array_equal(noise, reference_noise):
            raise ValueError("Precision cases do not share standardized noise")
        if case_index == 0 or not paired:
            for trial, seed in enumerate(seeds):
                expected = np.random.default_rng(np.random.SeedSequence(seed)).standard_normal(
                    (len(data["stations_m"]), 2))
                if not np.array_equal(expected, noise[trial]):
                    raise ValueError("Standardized noise differs from recorded seed")
        model = BearingModel(config["station_positions_m"], covariance,
                             rotations=config["station_rotations"])
        angles, jacobian = model.geometry(truth)
        reconstructed = angles+np.einsum("mij,nmj->nmi", model.chol, noise)
        reconstructed[..., 0] = wrap_angle(reconstructed[..., 0])
        np.testing.assert_allclose(reconstructed, data["observations"][indices], rtol=0, atol=1e-14)
        for dimension in range(3):
            offset = np.zeros(3); offset[dimension] = 1e-3
            finite = (model.angles(truth+offset)-model.angles(truth-offset))/(2e-3)
            maximum_error = max(maximum_error, float(np.max(np.abs(finite-jacobian[..., dimension]))))
            np.testing.assert_allclose(finite, jacobian[..., dimension], rtol=1e-7, atol=1e-10)
        progress.update(case_index+1, len(expanded))
    return maximum_error


def verify_integrity(config, data, result_root, result_manifest):
    summary_root = ROOT/"data/summary"/config["run_name"]
    summary = read_config(summary_root/"manifest.json")
    if (summary["config_id"] != config_id(config) or summary["result_manifest"] != result_manifest
            or summary["runtime"] != result_manifest["runtime"]
            or summary["missing"] or summary["partial"]):
        raise ValueError("Summary identity or completeness mismatch")
    total = len(data["observations"])*len(config["methods"])
    if len(summary["record_sha256"]) != total:
        raise ValueError("Summary record count differs from protocol")
    for method in config["methods"]:
        directory = result_root/method
        if (sum(1 for _ in directory.glob("*.json")) != len(data["observations"])
                or sum(1 for _ in directory.glob("*.npz")) != len(data["observations"])):
            raise ValueError("Result file count mismatch: "+method)
    progress = Progress("result integrity")
    progress.update(0, total)
    checked = successes = 0
    for index in range(len(data["observations"])):
        for method in config["methods"]:
            path = result_root/method/f"{index:06d}.json"
            record = read_config(path)
            seed = data["seeds"][index].tolist()
            seed[-1] = config["methods"].index(method)+1
            if (record["index"] != index or record["method"] != method
                    or record["case"] != str(data["cases"][index])
                    or record["trial"] != int(data["trials"][index]) or record["seed"] != seed):
                raise ValueError("Record identity mismatch: "+str(path))
            relative = str(path.relative_to(result_root))
            if (file_hash(path) != summary["record_sha256"][relative]
                    or file_hash(path.with_suffix(".npz")) != record["array_sha256"]):
                raise ValueError("Result checksum mismatch: "+str(path))
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays:
                if record["success"]:
                    mean, covariance = arrays["mean"], arrays["covariance"]
                    if (mean.shape != (3,) or covariance.shape != (3, 3)
                            or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covariance))):
                        raise ValueError("Invalid successful output: "+str(path))
                    if not np.allclose(covariance, covariance.T, rtol=1e-9, atol=1e-12):
                        raise ValueError("Nonsymmetric output covariance")
                    np.linalg.cholesky(covariance)
                    if method == "svn":
                        storage = config.get("storage", {})
                        if not storage.get("save_history", True) and "history" in arrays:
                            raise ValueError("Unexpected full trajectory in terminal-only storage")
                        if storage.get("save_initial_particles", True):
                            if arrays["initial_particles"].shape != (config["svn"]["particles"], 3):
                                raise ValueError("Invalid initial particle array")
                        if storage.get("save_terminal_particles", False):
                            terminal = arrays["terminal_particles"]
                            if (terminal.shape != (config["svn"]["particles"], 3)
                                    or not np.all(np.isfinite(terminal))):
                                raise ValueError("Invalid terminal particles")
                            np.testing.assert_allclose(terminal.mean(axis=0), mean, rtol=0, atol=1e-12)
                            centered = terminal-mean
                            np.testing.assert_allclose(centered.T@centered/len(terminal), covariance,
                                                       rtol=1e-12, atol=1e-12)
                elif not record["error"]:
                    raise ValueError("A failed trial has no error record")
            successes += int(record["success"]); checked += 1
            progress.update(checked, total)
    for relative, digest in summary["artifact_sha256"].items():
        if file_hash(summary_root/relative) != digest:
            raise ValueError("Summary artifact checksum mismatch: "+relative)
    return checked, successes


def verify_regression(config, data, result_root):
    indices = np.flatnonzero(data["trials"] < config["validation"]["trials_per_case"]).tolist()
    progress = Progress("optional SVN regression")
    progress.update(0, len(indices))
    for number, index in enumerate(indices):
        path = result_root/"svn"/f"{index:06d}.json"
        record = read_config(path)
        if file_hash(path.with_suffix(".npz")) != record["array_sha256"]:
            raise ValueError("Regression input checksum mismatch")
        model = BearingModel(data["stations_m"], data["covariances"][index],
                             data["observations"][index], data["rotations"])
        current = run_method("svn", model, config,
                             np.random.default_rng(np.random.SeedSequence(record["seed"])))
        if current["success"] != record["success"] or current["error"] != record["error"]:
            raise ValueError("Regression success/error status changed")
        if record["success"]:
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as saved:
                for key in ("mean", "covariance", "initial_particles", "history"):
                    if key in saved:
                        np.testing.assert_array_equal(current[key], saved[key])
                if "terminal_particles" in saved:
                    np.testing.assert_array_equal(current["history"][-1], saved["terminal_particles"])
            for key in ("step_trace", "maximum_direction_trace"):
                np.testing.assert_array_equal(current["diagnostics"][key], record["diagnostics"][key])
        progress.update(number+1, len(indices))
    return len(indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checks", nargs="+", choices=["source","integrity","regression"],
                        default=["source","integrity"])
    args = parser.parse_args()
    config = read_config(args.config)
    runtime = check_frozen_runtime(config, args.config)
    obs_root, obs_path = observation_paths(config)
    validate_observation_lineage(config, read_config(obs_root/"manifest.json"), file_hash(obs_path))
    maximum_error = 0.
    checked = successes = regressions = 0
    mode, result_id = "inputs_only", None
    with np.load(obs_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
        if "source" in args.checks:
            maximum_error = verify_inputs(config, data)
        if set(args.checks) & {"integrity","regression"}:
            result_root = ROOT/config["validation"]["reference_run"]
            expected_root = ROOT/"data/results"/config["run_name"]
            if result_root != expected_root:
                raise ValueError("Validation result root differs from active run")
            manifest = read_config(result_root/"manifest.json")
            mode = validate_result_lineage(config, manifest, runtime)
            result_id = manifest["config_id"]
            if "integrity" in args.checks:
                checked, successes = verify_integrity(config, data, result_root, manifest)
            if "regression" in args.checks:
                regressions = verify_regression(config, data, result_root)
    output = ROOT/"data/verification"/config["run_name"]/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"report.json", {
        "success": True, "checks": args.checks, "lineage_mode": mode,
        "active_config_id": config_id(config), "result_config_id": result_id,
        "maximum_geometry_jacobian_absolute_error": maximum_error,
        "records_verified": checked, "successful_records": successes,
        "exact_regression_runs": regressions, "runtime": runtime})
    print(f"VERIFIED {output}", flush=True)


if __name__ == "__main__":
    main()
