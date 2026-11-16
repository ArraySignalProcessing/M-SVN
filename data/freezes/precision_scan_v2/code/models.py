"""Static bearing model and analytic multi-LOS conversion derivatives.

Angles are (azimuth, elevation) in radians; rotations map local to map axes.
No signal-level covariance estimation is performed here.
"""
import hashlib
import ast
import json
import platform
import shutil
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import block_diag

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).with_name("config.json")
COMPUTATION_SOURCES = (
    "models.py", "methods.py", "generate_data.py", "run_methods.py",
    "summarize.py", "verify.py",
)


def read_config(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_manifest():
    return {"python": sys.version, "platform": platform.platform(),
            "packages": {name: version(name) for name in ("numpy", "scipy", "matplotlib")},
            "source_sha256": {name: file_hash(Path(__file__).parent/name)
                              for name in COMPUTATION_SOURCES}}


def validate_protocol(config):
    """Check the declared run before creating inputs, records, or summaries."""
    count = config["trials_per_case"]
    cases = list(experiment_cases(config))
    if not isinstance(count, int) or count < 1 or not cases:
        raise ValueError("Nonempty cases and a positive trial count are required")
    if len({name for name, _, _ in cases}) != len(cases):
        raise ValueError("Case names must be unique")
    methods = config["methods"]
    if not methods or len(set(methods)) != len(methods) or set(methods)-{"ml_fim","cpa","svn"}:
        raise ValueError("Invalid or duplicate methods")
    design = config.get("design", {})
    expected = {"total_cases": len(cases), "observations": len(cases)*count,
                "method_runs": len(cases)*count*len(methods)}
    for key, value in expected.items():
        if key in design and design[key] != value:
            raise ValueError("Inconsistent design count: "+key)
    levels = config.get("statistics", {}).get("coverage_levels", [])
    if len(levels) != len(set(levels)) or any(not 0 < a < 1 for a in levels):
        raise ValueError("Coverage levels must be distinct probabilities")
    if design.get("scan_parameter") == "epsilon_mrad":
        fine = design["fine_angle_indices"]
        if fine != [1, 2]:
            raise ValueError("This scan uses station-1 elevation and station-2 azimuth")
        first = cases[0][1]
        epsilons = []
        for metadata, (_, point, _) in zip(config["cases"], cases):
            epsilon = metadata["epsilon_mrad"]
            epsilons.append(epsilon)
            expected_std = np.full(6, design["coarse_std_mrad"], dtype=float)
            expected_std[fine] = epsilon
            if (not np.array_equal(point, first)
                    or not np.array_equal(np.asarray(metadata["std_mrad"]).ravel(), expected_std)
                    or any(metadata["correlation"]) or metadata["role_shift"] != 0):
                raise ValueError("Only epsilon may change in the precision scan")
        if len(set(epsilons)) != len(epsilons):
            raise ValueError("Precision levels must be distinct")
        if config.get("observation_source") or config.get("layout_migration"):
            raise ValueError("A new precision scan cannot reuse the old run's lineage")


def observation_seed(config, case_index, trial):
    group = 0 if config.get("design", {}).get("paired_across_precision") else case_index
    return [config["seed"], group, trial, 0]


def write_json(path, value):
    """Exclusive creation: an existing observation/result is never replaced."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


class Progress:
    def __init__(self, label, interval=None, parent=None):
        self.label, self.interval = label, interval
        self.parent = parent
        self.terminal = sys.stdout.isatty()
        self.interval = interval if interval is not None else (0.2 if self.terminal else 10)
        self.started = perf_counter()
        self.last = self.started
        self.done, self.total, self.detail = 0, 0, ''

    def update(self, done, total, detail=""):
        self.done, self.total, self.detail = done, total, detail
        if self.parent is not None:
            self.parent._render(f'{self.label} {done}/{total} {detail}', nested=True)
            return
        self._render()

    def _render(self, child='', nested=False):
        done, total, detail = self.done, self.total, self.detail
        now = perf_counter()
        if (nested or done not in (0, total)) and now-self.last < self.interval:
            return
        elapsed = now-self.started
        eta = elapsed*(total-done)/done if done else float("nan")
        remaining = f"{eta:.1f}s" if np.isfinite(eta) else "pending"
        percent = 100*done/total if total else 100.0
        line = (f"[{self.label}] {done}/{total} {percent:.1f}% elapsed={elapsed:.1f}s "
                f"remaining={remaining} {detail} {child}").rstrip()
        if self.terminal:
            width = max(1, shutil.get_terminal_size().columns-1)
            sys.stdout.write('\r\033[2K'+line[:width])
            if not nested and done == total:
                sys.stdout.write('\n')
            sys.stdout.flush()
        else:
            print(line, flush=True)
        self.last = now


def wrap_angle(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


def make_covariances(sigma_mrad, correlations):
    rho = np.asarray(correlations, dtype=float)
    if np.any(np.abs(rho) >= 1):
        raise ValueError("Each correlation must lie strictly between -1 and 1")
    cov = np.tile(np.eye(2), (len(rho), 1, 1))
    cov[:, 0, 1] = cov[:, 1, 0] = rho
    return cov * (float(sigma_mrad) * 1e-3) ** 2


def experiment_cases(config):
    """Expand explicit pilot cases, retaining the legacy scalar-noise schema."""
    if "cases" in config:
        for case in config["cases"]:
            std = np.asarray(case["std_mrad"], dtype=float)*1e-3
            rho = np.asarray(case["correlation"], dtype=float)
            m = len(config["station_positions_m"])
            if (std.shape != (m, 2) or rho.shape != (m,)
                    or not np.all(np.isfinite(std)) or not np.all(std > 0)
                    or not np.all(np.isfinite(rho)) or np.any(np.abs(rho) >= 1)):
                raise ValueError("Invalid explicit noise case")
            cov = std[:, :, None]*std[:, None, :]
            cov[:, 0, 1] *= rho
            cov[:, 1, 0] *= rho
            yield case["name"], np.asarray(case["position_m"], dtype=float), cov
    else:
        for target in config["targets"]:
            for sigma in config["sigma_mrad"]:
                yield (f"{target['name']}_sigma_{sigma:g}mrad",
                       np.asarray(target["position_m"], dtype=float),
                       make_covariances(sigma, config["correlation"]))


class BearingModel:
    def __init__(self, stations, covariances, observation=None, rotations=None):
        self.stations = np.asarray(stations, dtype=float)
        self.m = len(self.stations)
        self.rotations = (np.tile(np.eye(3), (self.m, 1, 1)) if rotations is None
                          else np.asarray(rotations, dtype=float))
        self.covariances = np.asarray(covariances, dtype=float)
        if self.stations.shape != (self.m, 3) or self.covariances.shape != (self.m, 2, 2):
            raise ValueError("Invalid station or covariance shape")
        if self.rotations.shape != (self.m, 3, 3):
            raise ValueError("Invalid rotation shape")
        if not np.allclose(self.rotations.transpose(0, 2, 1) @ self.rotations, np.eye(3)):
            raise ValueError("Rotations must be orthogonal")
        if not np.allclose(np.linalg.det(self.rotations), 1):
            raise ValueError("Rotations must have determinant +1")
        if not np.allclose(self.covariances, self.covariances.transpose(0, 2, 1)):
            raise ValueError("Covariances must be symmetric")
        self.chol = np.linalg.cholesky(self.covariances)
        self.full_covariance = block_diag(*self.covariances)
        self.y = None if observation is None else np.asarray(observation, dtype=float)
        if self.y is not None and self.y.shape != (self.m, 2):
            raise ValueError("Invalid observation shape")

    def geometry(self, position):
        delta = np.asarray(position)[..., None, :] - self.stations
        local = np.einsum("mji,...mj->...mi", self.rotations, delta)
        x, y, z = np.moveaxis(local, -1, 0)
        horizontal2 = x*x + y*y
        horizontal = np.sqrt(horizontal2)
        range2 = horizontal2 + z*z
        if np.any(horizontal <= 1e-12) or not np.all(np.isfinite(range2)):
            raise ValueError("Bearing coordinate singularity or nonfinite position")
        angles = np.stack((np.arctan2(y, x), np.arctan2(z, horizontal)), axis=-1)
        zero = np.zeros_like(x)
        az = np.stack((-y / horizontal2, x / horizontal2, zero), axis=-1)
        el = np.stack((-x*z / (horizontal*range2), -y*z / (horizontal*range2),
                       horizontal / range2), axis=-1)
        jac_local = np.stack((az, el), axis=-2)
        jac = np.einsum("...mai,mji->...maj", jac_local, self.rotations)
        return angles, jac

    def angles(self, position):
        return self.geometry(position)[0]

    def whitened(self, position):
        if self.y is None:
            raise ValueError("An observation is required")
        angles, jac = self.geometry(position)
        residual = self.y - angles
        residual[..., 0] = wrap_angle(residual[..., 0])
        white = np.linalg.solve(self.chol, residual[..., None])[..., 0]
        white_jac = np.linalg.solve(self.chol, jac)
        return white, white_jac

    def evaluate(self, position):
        white, jac = self.whitened(position)
        log_density = -0.5 * np.sum(white*white, axis=(-2, -1))
        score = np.einsum("...mai,...ma->...i", jac, white)
        information = np.einsum("...mai,...maj->...ij", jac, jac)
        return log_density, score, information


def los_conversion(angles, stations, rotations=None, derivatives=False):
    """Unweighted infinite-LOS least squares; analytic implicit derivatives.

    Returns f, df/dtheta (3,2M), d2f/dtheta2 (3,2M,2M) when requested.
    No pair estimates are fused as if they were independent.
    """
    angles, stations = np.asarray(angles), np.asarray(stations)
    m = len(stations)
    rot = np.tile(np.eye(3), (m, 1, 1)) if rotations is None else np.asarray(rotations)
    phi, el = angles.T
    cp, sp, ce, se = np.cos(phi), np.sin(phi), np.cos(el), np.sin(el)
    u = np.stack((ce*cp, ce*sp, se), axis=1)
    du = np.stack((np.stack((-ce*sp, ce*cp, np.zeros(m)), axis=1),
                   np.stack((-se*cp, -se*sp, ce), axis=1)), axis=1)
    ddu = np.empty((m, 2, 2, 3))
    ddu[:, 0, 0] = np.stack((-ce*cp, -ce*sp, np.zeros(m)), axis=1)
    ddu[:, 0, 1] = ddu[:, 1, 0] = np.stack((se*sp, -se*cp, np.zeros(m)), axis=1)
    ddu[:, 1, 1] = -u
    u = np.einsum("mij,mj->mi", rot, u)
    du = np.einsum("mij,maj->mai", rot, du)
    ddu = np.einsum("mij,mabj->mabi", rot, ddu)
    ai = np.eye(3) - np.einsum("mi,mj->mij", u, u)
    a = ai.sum(axis=0)
    np.linalg.cholesky(a)
    p = np.linalg.solve(a, np.einsum("mij,mj->i", ai, stations))
    if not derivatives:
        return p
    da = np.empty((2*m, 3, 3))
    dda = np.zeros((2*m, 2*m, 3, 3))
    for i in range(m):
        for j in range(2):
            k = 2*i+j
            da[k] = -np.outer(du[i, j], u[i]) - np.outer(u[i], du[i, j])
            for l in range(2):
                dda[k, 2*i+l] = (-np.outer(ddu[i, j, l], u[i])
                                 - np.outer(u[i], ddu[i, j, l])
                                 - np.outer(du[i, j], du[i, l])
                                 - np.outer(du[i, l], du[i, j]))
    jac = np.stack([np.linalg.solve(a, da[k] @ (stations[k//2]-p))
                    for k in range(2*m)], axis=1)
    hess = np.empty((3, 2*m, 2*m))
    for j in range(2*m):
        for k in range(2*m):
            rhs = -da[j] @ jac[:, k] - da[k] @ jac[:, j]
            if j//2 == k//2:
                rhs += dda[j, k] @ (stations[j//2]-p)
            hess[:, j, k] = np.linalg.solve(a, rhs)
    return p, jac, hess


def observation_paths(config):
    source = config.get('observation_source')
    directory = ROOT/source['path'] if source else ROOT/config.get('input_directory', 'data/inputs')
    return directory, directory/'observations.npz'


def validate_observation_lineage(config, manifest, observation_hash):
    """Bind reused measurements to their original identity, not new algorithm hashes."""
    if manifest['config_id'] != config_id(manifest['config']):
        raise ValueError('Observation manifest configuration identity is invalid')
    if observation_hash != manifest['observation_sha256']:
        raise ValueError('Observation array hash mismatch')
    source = config.get('observation_source')
    if source:
        if (manifest['config_id'] != source['config_id']
                or observation_hash != source['observation_sha256']):
            raise ValueError('Reused observation source differs from the selected source')
        for key in ('seed','station_positions_m','station_rotations','trials_per_case','cases'):
            if config[key] != manifest['config'][key]:
                raise ValueError('Measurement-generation settings differ: '+key)
    elif manifest['config_id'] != config_id(config):
        raise ValueError('Observation and active configuration mismatch')
    if not source and manifest['runtime'] != runtime_manifest():
        raise ValueError('Observation generation source or environment mismatch')
    expected = config.get('design', {}).get('observations')
    if expected is not None and manifest['records'] != expected:
        raise ValueError('Observation count differs from active design')


def check_frozen_runtime(config, config_path=DEFAULT_CONFIG):
    validate_protocol(config)
    current = runtime_manifest()
    if config.get('design', {}).get('require_frozen_sources'):
        path = ROOT/config['freeze_manifest']
        frozen = read_config(path)
        if frozen['config_id'] != config_id(config):
            raise ValueError('Active configuration differs from frozen protocol')
        if file_hash(Path(config_path)) != frozen['config_sha256']:
            raise ValueError('Canonical configuration file differs from frozen copy')
        if current != frozen['runtime']:
            raise ValueError('Active source or environment differs from frozen code')
        if frozen.get('layout_migration_sha256') and file_hash(ROOT/config['layout_migration']) != frozen['layout_migration_sha256']:
            raise ValueError('Layout migration record differs from frozen maintenance code')
        if file_hash(ROOT/'code/requirements.txt') != frozen['requirements_sha256']:
            raise ValueError('Requirements differ from frozen code')
        for name, digest in frozen.get('source_snapshot_sha256', {}).items():
            if file_hash(path.parent/'code'/name) != digest:
                raise ValueError('Frozen source snapshot changed: '+name)
    return current



def validate_result_lineage(config, manifest, runtime):
    """Authenticate original results after a declared, numerically identical layout migration."""
    current = manifest == {'config_id': config_id(config), 'config': config,
                           'observation_sha256': file_hash(observation_paths(config)[1]),
                           'runtime': runtime, 'observation_source': config.get('observation_source'),
                           'freeze_manifest': config.get('freeze_manifest')}
    if current:
        return 'current'
    migration_path = config.get('layout_migration')
    if not migration_path:
        raise ValueError('Result source/configuration differs from the active protocol')
    migration = read_config(ROOT/migration_path)
    result_path = ROOT/'data/results'/config['run_name']/'manifest.json'
    if (migration['active_config_id'] != config_id(config)
            or file_hash(result_path) != migration['result_manifest_sha256']
            or manifest != read_config(result_path)):
        raise ValueError('Result is not the immutable run bound by the layout migration')
    original_path = ROOT/migration['original_freeze_manifest']
    if file_hash(original_path) != migration['original_freeze_manifest_sha256']:
        raise ValueError('Original formal code snapshot identity changed')
    original = read_config(original_path)
    if manifest['config_id'] != original['config_id'] or manifest['runtime'] != original['runtime']:
        raise ValueError('Original result and formal freeze do not match')
    def scientific_protocol(value):
        value = read_config_value(value)
        for key in ('validation', 'freeze_manifest', 'layout_migration'):
            value.pop(key, None)
        value.get('observation_source', {}).pop('path', None)
        return value
    if scientific_protocol(config) != scientific_protocol(manifest['config']):
        raise ValueError('Scientific experiment settings changed during layout migration')
    snapshot = original_path.parent/'code'
    for filename in ('methods.py', 'models.py', 'summarize.py'):
        if file_hash(snapshot/filename) != original['runtime']['source_sha256'][filename]:
            raise ValueError('Original scientific source snapshot changed: '+filename)
    if file_hash(ROOT/'code/methods.py') != file_hash(snapshot/'methods.py'):
        raise ValueError('Numerical algorithm changed during layout migration')
    def nodes(path):
        return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(path.read_text()).body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for filename, names in (
        ('models.py', ('wrap_angle', 'make_covariances', 'experiment_cases', 'BearingModel', 'los_conversion')),
        ('summarize.py', ('gaussian_metrics', 'aggregate', 'paired_bootstrap'))):
        before, after = nodes(snapshot/filename), nodes(ROOT/'code'/filename)
        if any(before[name] != after[name] for name in names):
            raise ValueError('Scientific calculation changed during layout migration: '+filename)
    if manifest['observation_sha256'] != config['observation_source']['observation_sha256']:
        raise ValueError('Shared observation identity changed')
    return 'layout_migrated'


def read_config_value(value):
    return json.loads(json.dumps(value))
