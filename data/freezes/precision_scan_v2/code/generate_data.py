"""Generate immutable shared angular observations; no algorithm is run."""
import argparse
import numpy as np
from models import (ROOT, DEFAULT_CONFIG, BearingModel, experiment_cases, read_config,
                    config_id, file_hash, runtime_manifest, write_json, wrap_angle, Progress, observation_paths,
                    validate_observation_lineage, check_frozen_runtime, observation_seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    config = read_config(args.config)
    runtime = check_frozen_runtime(config, args.config)
    root, data_path = observation_paths(config)
    if config.get("observation_source") or root.exists():
        if not data_path.is_file() or not (root/"manifest.json").is_file():
            raise FileExistsError(f"Incomplete input directory; inspect before resuming: {root}")
        manifest = read_config(root/"manifest.json")
        validate_observation_lineage(config, manifest, file_hash(data_path))
        print(f"Verified reuse of {manifest['records']} observations: {data_path}")
        return
    stations = np.asarray(config["station_positions_m"])
    rotations = np.asarray(config["station_rotations"])
    trials = config["trials_per_case"]
    if trials < 1:
        raise ValueError("trials_per_case must be positive")
    expanded = list(experiment_cases(config))
    if not expanded or len({c[0] for c in expanded}) != len(expanded):
        raise ValueError("Cases must be nonempty with unique names")
    total = len(expanded)*trials
    progress = Progress("generate observations")
    progress.update(0, total)
    observations, truth, covariances, seeds, cases, trial_ids, noises = [], [], [], [], [], [], []
    for case_index, (case_name, point, cov) in enumerate(expanded):
        model = BearingModel(stations, cov, rotations=rotations)
        angles = model.angles(point)
        for trial in range(trials):
            seed = observation_seed(config, case_index, trial)
            rng = np.random.default_rng(np.random.SeedSequence(seed))
            noise = rng.standard_normal((len(stations), 2))
            observation = angles + np.einsum("mij,mj->mi", model.chol, noise)
            observation[:, 0] = wrap_angle(observation[:, 0])
            observations.append(observation)
            truth.append(point)
            covariances.append(cov)
            seeds.append(seed)
            cases.append(case_name)
            trial_ids.append(trial)
            noises.append(noise)
            progress.update(len(observations), total,
                            f"case={case_index+1}/{len(expanded)} trial={trial+1}/{trials}")
    root.mkdir(parents=True, exist_ok=False)
    data_path = root / "observations.npz"
    with data_path.open("xb") as stream:
        np.savez_compressed(stream, observations=np.asarray(observations), truth_m=np.asarray(truth),
                            covariances=np.asarray(covariances), seeds=np.asarray(seeds),
                            cases=np.asarray(cases), trials=np.asarray(trial_ids),
                            stations_m=stations, rotations=rotations,
                            standard_normal_noise=np.asarray(noises))
    manifest = {"config": config, "config_id": config_id(config), "runtime": runtime,
                "observation_sha256": file_hash(data_path), "records": total,
                "angle_order": ["azimuth", "elevation"], "angle_unit": "rad",
                "covariance_unit": "rad^2"}
    write_json(root / "manifest.json", manifest)
    print(f"Saved {total} shared observations: {data_path}", flush=True)


if __name__ == "__main__":
    main()
