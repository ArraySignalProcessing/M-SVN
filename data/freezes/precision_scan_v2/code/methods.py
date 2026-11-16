"""ML-FIM and CPA baselines, and ML-FIM-initialized unbounded block SVN.

SVN follows the frozen author-repository adaptation: direct per-particle block
updates, bandwidth=d, original Python direction-norm step schedule. No spatial
truncation, damping, trial steps, information-norm cap, or random reset.
"""
from time import perf_counter
import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import least_squares
from models import los_conversion


def check_spd(matrix):
    matrix = np.asarray(matrix)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Nonfinite covariance or information")
    if not np.allclose(matrix, np.swapaxes(matrix, -1, -2), rtol=1e-9, atol=1e-12):
        raise ValueError("Matrix is not symmetric")
    return np.linalg.cholesky(matrix)


def ml_fim(model, config):
    scale = config["scale_m"]
    initial = los_conversion(model.y, model.stations, model.rotations) / scale

    def residual(x):
        return model.whitened(x * scale)[0].reshape(-1)

    def jacobian(x):
        return -scale * model.whitened(x * scale)[1].reshape(-1, 3)

    solution = least_squares(residual, initial, jac=jacobian, **config["ml"])
    if not solution.success:
        raise RuntimeError("ML solver: " + solution.message)
    mean = solution.x * scale
    _, _, fim = model.evaluate(mean)
    factor = check_spd(fim)
    cov = cho_solve((factor, True), np.eye(3))
    check_spd(cov)
    return {"mean": mean, "covariance": cov,
            "diagnostics": {"solver_message": solution.message, "nfev": int(solution.nfev),
                            "cost": float(solution.cost), "optimality": float(solution.optimality),
                            "fim_eigenvalues": np.linalg.eigvalsh(fim).tolist(),
                            "fim_condition": float(np.linalg.cond(fim))}}


def cpa(model):
    point, jac, hess = los_conversion(model.y, model.stations, model.rotations, True)
    sigma = model.full_covariance
    bias = 0.5 * np.einsum("aij,ji->a", hess, sigma)
    hs = hess @ sigma
    cov = jac @ sigma @ jac.T + 0.5 * np.einsum("aij,bji->ab", hs, hs)
    check_spd(cov)
    return {"mean": point-bias, "covariance": cov,
            "diagnostics": {"raw_position": point.tolist(), "bias_correction": bias.tolist()}}


def svn_direction(x, evaluate, bandwidth):
    """Repository block SVN direction; no extra multiplication by the Gram.

    Matches python/SVN/SVN_2D_test_cases.ipynb class SVN at bandwidth=1;
    bandwidth=d matches the scaled metric in MATLAB/samplers/stein/SVN_H.m.
    """
    _, score, curvature = evaluate(x)
    n = len(x)
    metric = curvature.mean(axis=0)/bandwidth
    check_spd(metric)
    delta = x[:,None,:]-x[None,:,:]
    transformed = delta @ metric
    gram = np.exp(-.5*np.einsum("abi,abi->ab",delta,transformed))
    gradient = gram[:,:,None]*transformed
    velocity = (gram @ score+gradient.sum(axis=1))/n
    blocks = (np.einsum("ab,bij->aij",gram**2,curvature)
              +np.einsum("abi,abj->aij",gradient,gradient))/n
    check_spd(blocks)
    direction = np.linalg.solve(blocks,velocity[:,:,None])[:,:,0]
    if not np.all(np.isfinite(direction)):
        raise ValueError("Nonfinite SVN direction")
    return direction


def svn(model, config, rng, progress=None):
    settings = config["svn"]
    baseline = ml_fim(model, config)
    scale = config["scale_m"]
    center = baseline["mean"]/scale
    factor = check_spd(baseline["covariance"]/(scale*scale))
    initial = []
    for _ in range(settings["particles"]):
        candidate = center+factor @ rng.standard_normal(3)
        initial.append(candidate)
    x = np.asarray(initial)

    def evaluate(x):
        density,score,curvature = model.evaluate(x*scale)
        return density,score*scale,curvature*scale*scale

    steps = settings["iterations"]
    history = np.empty((steps,*x.shape))
    shifts, step_trace = [], []
    step, previous = settings["step"], np.inf
    for iteration in range(steps):
        direction = svn_direction(x,evaluate,settings["bandwidth"])
        shift = float(np.max(np.abs(direction)))
        x = x+step*direction
        if not np.all(np.isfinite(x)):
            raise RuntimeError(f"SVN nonfinite update at iteration {iteration}; no reset applied")
        history[iteration] = x*scale
        shifts.append(shift)
        step_trace.append(step)
        step *= 1.01 if shift < previous else .9
        previous = shift
        if progress:
            progress(iteration+1,steps)
    final = history[-1]
    mean = final.mean(axis=0)
    centered = final-mean
    covariance = centered.T @ centered/len(final)
    check_spd(covariance)
    return {"mean": mean,"covariance": covariance,"history": history,
            "initial_particles": np.asarray(initial)*scale,
            "diagnostics": {"algorithm": "repository_block_svn_ml_unbounded",
                            "iterations": steps,"particles": len(x),
                            "output": "terminal ensemble only", "initial_ml": baseline["diagnostics"],
                            "step_trace": step_trace,"maximum_direction_trace": shifts,
                            "differences_from_repository": "multistation likelihood, bandwidth=d, ML/FIM initialization, normalized coordinates, no spatial truncation or boundary checks; numerical failures recorded without resets; Python norm-based step schedule"}}


def run_method(name, model, config, rng, progress=None):
    started = perf_counter()
    try:
        if name == "ml_fim":
            result = ml_fim(model, config)
        elif name == "cpa":
            result = cpa(model)
        elif name == "svn":
            result = svn(model, config, rng, progress)
        else:
            raise ValueError(f"Unknown method {name}")
        result.update(success=True, error="")
    except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
        result = {"success": False, "error": f"{type(exc).__name__}: {exc}",
                  "mean": np.full(3, np.nan), "covariance": np.full((3, 3), np.nan),
                  "diagnostics": {}}
    result["elapsed_s"] = perf_counter()-started
    return result
