"""Summarise frozen output moments with Gaussian surrogate scores and empirical coverage."""
import argparse
import csv
import json
import shutil
import tempfile
from collections import defaultdict
from time import perf_counter
import numpy as np
from scipy.stats import chi2
from models import (ROOT, DEFAULT_CONFIG, read_config, config_id, file_hash,
                    write_json, Progress, runtime_manifest, observation_paths,
                    validate_observation_lineage, check_frozen_runtime, validate_result_lineage,
                    BearingModel, experiment_cases)

LEVELS = (0.5, 0.8, 0.95)


def gaussian_metrics(mean, covariance, truth, levels=LEVELS):
    factor = np.linalg.cholesky(covariance)
    error = mean-truth
    whitened = np.linalg.solve(factor, error)
    mahal = float(whitened @ whitened)
    logdet = float(2*np.log(np.diag(factor)).sum())
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    values = {'nll': 0.5*(3*np.log(2*np.pi)+logdet+mahal),
              'nll_constant': float(1.5*np.log(2*np.pi)),
              'nll_logdet_term': 0.5*logdet, 'nll_mahalanobis_term': 0.5*mahal,
              'logdet_covariance': logdet, 'error_m': float(np.linalg.norm(error)),
              'squared_error_m2': float(error @ error), 'nees': mahal,
              'covariance_condition_number': float(eigenvalues[-1]/eigenvalues[0])}
    for a, axis in enumerate('xyz'):
        values.update({f'mean_{axis}_m': float(mean[a]), f'error_{axis}_m': float(error[a]),
                       f'whitened_error_{axis}': float(whitened[a]),
                       f'covariance_eigenvalue_{a}_m2': float(eigenvalues[a])})
        for b, other in enumerate('xyz'):
            values[f'covariance_{axis}{other}_m2'] = float(covariance[a, b])
            values[f'covariance_eigenvector_{a}_{other}'] = float(eigenvectors[b, a])
    for level in levels:
        label = str(round(100*level))
        threshold = chi2.ppf(level, 3)
        values['covered_'+label] = int(mahal <= threshold)
        values['volume_'+label+'_m3'] = float(4*np.pi/3 * threshold**1.5 * np.exp(logdet/2))
    return values


def wilson_interval(hits, count):
    if count == 0:
        return None, None
    z = 1.959963984540054
    p = hits/count
    denominator = 1+z*z/count
    center = (p+z*z/(2*count))/denominator
    half = z*np.sqrt(p*(1-p)/count+z*z/(4*count*count))/denominator
    return float(center-half), float(center+half)


def write_csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_bootstrap(differences, replicates, seed):
    """Resample trial-level paired differences, never individual particles."""
    values = np.asarray(differences, dtype=float)
    if not len(values):
        return {}
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    means = np.empty(replicates)
    for start in range(0, replicates, 100):
        count = min(100, replicates-start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        means[start:start+count] = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {'mean_delta_nll': float(values.mean()), 'ci_low': float(low), 'ci_high': float(high)}


def add_transport_diagnostics(row, arrays, diagnostics):
    if 'history' not in arrays or row['method'] != 'svn':
        return None
    history = arrays['history']
    initial = arrays['initial_particles'] if 'initial_particles' in arrays else None
    if initial is None:
        return None  # Legacy records have no initial-to-first-update displacement.
    previous = np.concatenate((initial[None, :, :], history[:-1]), axis=0)
    movement = np.linalg.norm(history-previous, axis=2)
    row.update(svn_total_mean_particle_path_m=float(movement.mean(axis=1).sum()),
               svn_final_mean_particle_displacement_m=float(movement[-1].mean()),
               svn_final_maximum_particle_displacement_m=float(movement[-1].max()),
               svn_final_step=float(diagnostics['step_trace'][-1]),
               svn_final_maximum_direction=float(diagnostics['maximum_direction_trace'][-1]))
    return movement


def aggregate(rows, config):
    levels = config.get('statistics', {}).get('coverage_levels', LEVELS)
    volume_levels = config.get('statistics', {}).get('volume_levels', levels)
    thresholds = {level: float(chi2.ppf(level, 3)) for level in levels}
    by_index, grouped = defaultdict(list), defaultdict(list)
    for row in rows:
        by_index[row['index']].append(row)
        grouped[(row['case'], row['method'])].append(row)
    common = {index for index, entries in by_index.items()
              if len(entries) == len(config['methods']) and all(r['success'] for r in entries)}
    overview, calibration, failures = [], [], []
    for (case, method), entries in sorted(grouped.items()):
        valid = [r for r in entries if r['success']]
        runtime = np.asarray([r['elapsed_s'] for r in entries])
        meta = {key: entries[0][key] for key in ('target', 'noise', 'role_shift', 'rho', 'epsilon_mrad') if key in entries[0]}
        errors = defaultdict(int)
        for record in entries:
            if not record['success']:
                errors[record['error']] += 1
        for error, count in sorted(errors.items()):
            failures.append({'case': case, 'method': method, 'error_type': error.split(':', 1)[0],
                             'error': error, 'count': count})
        for population in ('available_success', 'common_success'):
            chosen = valid if population == 'available_success' else [r for r in valid if r['index'] in common]
            row = {'case': case, 'method': method, 'population': population, **meta,
                   'planned': config['trials_per_case'], 'records_present': len(entries),
                   'successful': len(valid), 'scored': len(chosen),
                   'failure_rate_present': 1-len(valid)/len(entries),
                   'mean_runtime_all_present_s': float(runtime.mean()),
                   'median_runtime_all_present_s': float(np.median(runtime)),
                   'p95_runtime_all_present_s': float(np.quantile(runtime, 0.95))}
            for level in levels:
                label = str(round(level*100))
                threshold = thresholds[level]
                conditional_hits = sum(r['nees'] <= threshold for r in chosen)
                own_hits = sum(r['nees'] <= threshold for r in valid)
                low, high = wilson_interval(conditional_hits, len(chosen))
                calibration.append({'case': case, 'method': method, 'population': population, **meta,
                                    'nominal': level, 'hits': conditional_hits, 'scored': len(chosen),
                                    'coverage': conditional_hits/len(chosen) if chosen else None,
                                    'ci_low': low, 'ci_high': high,
                                    'successful_and_covered_all_present': own_hits/len(entries),
                                    'successful_and_covered_all_planned': own_hits/config['trials_per_case']})
                row['success_and_covered_'+label+'_all_present'] = own_hits/len(entries)
                if chosen:
                    row['coverage_'+label] = conditional_hits/len(chosen)
                    row['coverage_'+label+'_ci_low'], row['coverage_'+label+'_ci_high'] = low, high
                    if level in volume_levels:
                        factor = 4*np.pi/3 * threshold**1.5
                        row['mean_volume_'+label+'_m3'] = float(
                            np.mean([factor*np.exp(r['logdet_covariance']/2) for r in chosen]))
            if chosen:
                row.update(mean_nll=float(np.mean([r['nll'] for r in chosen])),
                           rmse_m=float(np.sqrt(np.mean([r['squared_error_m2'] for r in chosen]))),
                           mean_nees=float(np.mean([r['nees'] for r in chosen])),
                           median_error_m=float(np.median([r['error_m'] for r in chosen])),
                           p95_error_m=float(np.quantile([r['error_m'] for r in chosen], 0.95)),
                           p99_error_m=float(np.quantile([r['error_m'] for r in chosen], 0.99)),
                           mean_nll_logdet_term=float(np.mean([r['nll_logdet_term'] for r in chosen])),
                           mean_nll_mahalanobis_term=float(np.mean([r['nll_mahalanobis_term'] for r in chosen])))
                bias = np.asarray([np.mean([r[f'error_{a}_m'] for r in chosen]) for a in 'xyz'])
                row['bias_norm_m'] = float(np.linalg.norm(bias))
                for axis, value in zip('xyz', bias):
                    row[f'bias_{axis}_m'] = float(value)
            overview.append(row)
    pairs, intervals = [], []
    settings = config.get('statistics')
    if settings and 'svn' in config['methods']:
        cases = [case['name'] for case in config['cases']]
        progress = Progress('paired bootstrap')
        total = len(cases)*(len(config['methods'])-1)
        progress.update(0, total)
        done = 0
        for case_index, case in enumerate(cases):
            case_indices = sorted(r['index'] for r in grouped.get((case, 'svn'), []) if r['index'] in common)
            for baseline_index, baseline in enumerate(n for n in config['methods'] if n != 'svn'):
                differences = []
                for index in case_indices:
                    values = {r['method']: r for r in by_index[index]}
                    delta = values['svn']['nll']-values[baseline]['nll']
                    differences.append(delta)
                    pairs.append({'case': case, 'index': index, 'trial': values['svn']['trial'],
                                  'baseline': baseline, 'population': 'common_success', 'delta_nll': delta})
                seed = [settings['bootstrap_seed'], case_index, baseline_index]
                intervals.append({'case': case, 'baseline': baseline, 'population': 'common_success',
                                  'paired_trials': len(differences), 'bootstrap_replicates': settings['bootstrap_replicates'],
                                  'seed': json.dumps(seed), **paired_bootstrap(differences, settings['bootstrap_replicates'], seed)})
                done += 1
                progress.update(done, total)
    return overview, calibration, failures, pairs, intervals


def precision_diagnostics(rows, calibration, config):
    """Postprocess the same trial records; never call an estimator."""
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row['index']][row['method']] = row
    common = {i for i, values in grouped.items()
              if len(values) == len(config['methods']) and all(r['success'] for r in values.values())}
    theories, shapes, components, deviations = [], [], [], []
    station = np.asarray(config['station_positions_m'], dtype=float)
    rotation = np.asarray(config['station_rotations'], dtype=float)
    if not np.allclose(rotation, np.tile(np.eye(3), (len(station), 1, 1))):
        raise ValueError("Cone-plane diagnostics require map-aligned station axes")
    covariance_by_case = {name: covariance for name, _, covariance in experiment_cases(config)}
    progress = Progress('precision diagnostics')
    progress.update(0, len(config['cases']))
    for case_index, metadata in enumerate(config['cases']):
        name = metadata['name']
        epsilon = metadata['epsilon_mrad']
        truth = np.asarray(metadata['position_m'], dtype=float)
        cov = covariance_by_case[name]
        model = BearingModel(station, cov, rotations=rotation)
        _, jac = model.geometry(truth)
        white_jac = np.linalg.solve(model.chol, jac)
        information = np.einsum('mai,maj->ij', white_jac, white_jac)
        linear_covariance = np.linalg.solve(information, np.eye(3))
        x, y, z = truth-station[0]
        slope = (truth[1]-station[1, 1])/(truth[0]-station[1, 0])
        horizontal2 = x*x+y*y
        acceleration = np.array([0., 0., z*((1+slope*slope)/horizontal2
                                           -(x+slope*y)**2/horizontal2**2)])
        st2 = linear_covariance[0, 0]
        chi = .5*st2*np.sqrt(acceleration @ information @ acceleration)
        mse = np.trace(linear_covariance)+.75*(acceleration @ acceleration)*st2**2
        theories.append({'case': name, 'epsilon_mrad': epsilon, 's_t_squared_m2': float(st2),
                         'chi': float(chi), 'predicted_mean_nees': float(3+3*chi**2),
                         'predicted_rmse_m': float(np.sqrt(mse))})
        indices = sorted(i for i in common if grouped[i]['ml_fim']['case'] == name)
        if indices:
            ml = [grouped[i]['ml_fim'] for i in indices]
            sv = [grouped[i]['svn'] for i in indices]
            errors = np.array([[r[f'error_{a}_m'] for a in 'xyz'] for r in ml])
            svn_covariance = np.array([[[r[f'covariance_{a}{b}_m2'] for b in 'xyz']
                                       for a in 'xyz'] for r in sv])
            swapped_nees = np.einsum('ni,ni->n', errors,
                np.linalg.solve(svn_covariance, errors[..., None])[..., 0])
            log_scale = np.array([(m['logdet_covariance']-s['logdet_covariance'])/3
                                  for m, s in zip(ml, sv)])
            # Identical center and determinant cancel the NLL constant/logdet terms.
            delta = .5*(swapped_nees*np.exp(-log_scale)-np.array([r['nees'] for r in ml]))
            shapes.append({'case': name, 'epsilon_mrad': epsilon,
                           'population': 'common_success', 'paired_trials': len(indices),
                           'mean_delta_nll_svn_shape_minus_ml': float(delta.mean())})
            positions = np.array([[r[f'mean_{a}_m'] for a in 'xyz'] for r in ml])
            _, jacobian = model.geometry(positions)
            projected = np.einsum('nmai,ni->nma', jacobian, errors).reshape(-1, 6)
            std = np.asarray(metadata['std_mrad'], dtype=float).reshape(6)*1e-3
            contributions = (projected/std)**2
            fine = config['design']['fine_angle_indices']
            coarse = [j for j in range(6) if j not in fine]
            qfine = contributions[:, fine].sum(axis=1)
            qcoarse = contributions[:, coarse].sum(axis=1)
            recorded = np.array([r['nees'] for r in ml])
            if not np.allclose(qfine+qcoarse, recorded, rtol=1e-6, atol=1e-7):
                raise ValueError("ML-FIM NEES angular decomposition mismatch: "+name)
            components.append({'case': name, 'epsilon_mrad': epsilon, 'method': 'ml_fim',
                               'population': 'common_success', 'scored': len(indices),
                               'mean_fine_angle_nees': float(qfine.mean()),
                               'mean_coarse_angle_nees': float(qcoarse.mean()),
                               'mean_nees': float(recorded.mean())})
        for method in config['methods']:
            selected = [r for r in calibration if r['case'] == name and r['method'] == method
                        and r['population'] == 'common_success' and r['coverage'] is not None]
            if selected:
                worst = max(selected, key=lambda r: abs(r['coverage']-r['nominal']))
                deviations.append({'case': name, 'epsilon_mrad': epsilon, 'method': method,
                                   'population': 'common_success', 'scored': worst['scored'],
                                   'max_absolute_gap_percentage_points':
                                       100*abs(worst['coverage']-worst['nominal']),
                                   'nominal_at_max': worst['nominal'],
                                   'coverage_at_max': worst['coverage']})
        progress.update(case_index+1, len(config['cases']))
    return {'theory_prediction': theories, 'shape_control': shapes,
            'nees_components': components, 'coverage_deviation': deviations}


def make_plots(output, overview, calibration, config, partial):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    common = [r for r in overview if r['population'] == 'common_success']
    # Each figure answers one question; never crowd all 49 configurations onto one axis.
    subsets = []
    targets = sorted({r.get('target', '') for r in common})
    for target in targets:
        selected = [r for r in common if r.get('target', '') == target and r.get('rho', 0) == 0 and r.get('role_shift', 0) == 0]
        subsets.append(('precision_'+(target or 'legacy'), selected, 'noise'))
    for noise in ('equal_1', 'unequal_0.1', 'unequal_0.05'):
        selected = [r for r in common if r.get('target') == 'A' and r.get('noise') == noise and r.get('role_shift') == 0]
        if selected:
            subsets.append(('correlation_'+noise, selected, 'rho'))
    selected = [r for r in common if r.get('target') == 'A' and r.get('noise') == 'unequal_0.1' and r.get('rho') == 0]
    if selected:
        subsets.append(('station_roles', selected, 'role_shift'))
    progress = Progress('plots')
    progress.update(0, len(subsets))
    for number, (filename, selected, key) in enumerate(subsets):
        labels = sorted({r.get(key, r['case']) for r in selected}, key=lambda x: (str(x).split('_')[0], float(str(x).split('_')[-1])))
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout='constrained')
        for method in config['methods']:
            values = {r.get(key, r['case']): r for r in selected if r['method'] == method}
            for ax, metric in zip(axes, ('mean_nll', 'coverage_95', 'mean_volume_95_m3')):
                ax.plot(range(len(labels)), [values.get(label, {}).get(metric, np.nan) for label in labels], 'o-', label=method)
        for ax, title in zip(axes, ('Mean Gaussian NLL', '95% coverage', 'Mean 95% volume (m3)')):
            ax.set(title=title, xticks=range(len(labels)), xticklabels=labels)
            ax.tick_params(axis='x', rotation=45)
            ax.grid(alpha=0.3)
        axes[1].axhline(0.95, color='gray', linestyle='--')
        axes[1].set_ylim(0, 1.05)
        axes[2].set_yscale('log')
        axes[0].legend()
        fig.suptitle(('PARTIAL: ' if partial else '')+filename)
        fig.savefig(output / (filename+'.png'), dpi=180)
        plt.close(fig)
        progress.update(number+1, len(subsets))
    for noise in ('equal_1', 'unequal_0.1', 'unequal_0.05'):
        selected = [r for r in calibration if r['population'] == 'common_success' and r.get('target') == 'A'
                    and r.get('noise') == noise and r.get('rho') == 0 and r.get('role_shift') == 0]
        if not selected:
            continue
        fig, ax = plt.subplots(figsize=(5, 5), layout='constrained')
        for method in config['methods']:
            values = sorted((r for r in selected if r['method'] == method), key=lambda r: r['nominal'])
            ax.plot([r['nominal'] for r in values], [r['coverage'] for r in values], 'o-', label=method)
        ax.plot([0, 1], [0, 1], '--', color='gray')
        ax.set(xlabel='Nominal probability', ylabel='Empirical coverage', xlim=(0, 1), ylim=(0, 1), title=noise)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.savefig(output / ('calibration_'+noise+'.png'), dpi=180)
        plt.close(fig)


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--allow-partial', action='store_true', help='Explicit exploratory summary; formal configuration forbids partial output')
    args = parser.parse_args()
    config = read_config(args.config)
    formal = config.get('design', {}).get('stage') == 'formal'
    if formal and args.allow_partial:
        raise ValueError('Formal summary requires all planned results; --allow-partial is exploratory only')
    runtime = check_frozen_runtime(config, args.config)
    output = ROOT/'data/summary'/config['run_name']
    if output.exists():
        raise FileExistsError(f'Summary already exists; inspect or verify instead of overwriting: {output}')
    obs_root, data_path = observation_paths(config)
    result_root = ROOT / 'data' / 'results' / config['run_name']
    result_manifest = json.loads((result_root / 'manifest.json').read_text())
    obs_manifest = json.loads((obs_root / 'manifest.json').read_text())
    observation_hash = file_hash(data_path)
    validate_observation_lineage(config, obs_manifest, observation_hash)
    validate_result_lineage(config, result_manifest, runtime)
    if observation_hash != result_manifest['observation_sha256']:
        raise ValueError('Result observation hash mismatch')
    with np.load(data_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in (
            "observations", "truth_m", "seeds", "cases", "trials")}
    expected = config.get('design', {}).get('observations')
    if expected is not None and len(data['observations']) != expected:
        raise ValueError('Saved observation count differs from planned design')
    case_metadata = {case['name']: case for case in config.get('cases', [])}
    # Coverage at all 99 levels is derived from NEES in aggregate(), not stored
    # as 198 extra hit/volume columns on every trial record.
    levels = config.get('statistics', {}).get('volume_levels', LEVELS)
    rows, missing = [], []
    transport_stream = None
    if config.get('storage', {}).get('save_history', True):
        transport_stream = tempfile.TemporaryFile(mode='w+', encoding='utf-8', newline='')
        transport_writer = csv.DictWriter(transport_stream, fieldnames=[
            'index', 'case', 'trial', 'iteration', 'mean_displacement_m',
            'max_displacement_m', 'step', 'maximum_direction'])
        transport_writer.writeheader()
    progress = Progress('validate and score')
    total = len(data['observations'])*len(config['methods'])
    progress.update(0, total)
    done, hashes = 0, {}
    for index in range(len(data['observations'])):
        for name in config['methods']:
            path = result_root / name / f'{index:06d}.json'
            if not path.exists():
                missing.append({'index': index, 'method': name})
            else:
                record = json.loads(path.read_text())
                expected_seed = data['seeds'][index].tolist()
                expected_seed[-1] = config['methods'].index(name)+1
                if (record['index'] != index or record['method'] != name
                        or record['case'] != str(data['cases'][index])
                        or record['trial'] != int(data['trials'][index]) or record['seed'] != expected_seed):
                    raise ValueError(f'Record identity mismatch: {path}')
                array_path = path.with_suffix('.npz')
                if file_hash(array_path) != record['array_sha256']:
                    raise ValueError(f'Result array hash mismatch: {array_path}')
                hashes[str(path.relative_to(result_root))] = file_hash(path)
                row = {key: record[key] for key in ('index', 'case', 'trial', 'method', 'success', 'error', 'elapsed_s')}
                metadata = case_metadata.get(row['case'])
                if metadata:
                    row.update(target=metadata['target'], noise=metadata['noise'],
                               role_shift=metadata['role_shift'], rho=metadata['correlation'][0])
                    if 'epsilon_mrad' in metadata:
                        row['epsilon_mrad'] = metadata['epsilon_mrad']
                if record['success']:
                    with np.load(array_path, allow_pickle=False) as arrays:
                        row.update(gaussian_metrics(arrays['mean'], arrays['covariance'], data['truth_m'][index], levels))
                        movement = add_transport_diagnostics(row, arrays, record['diagnostics'])
                        if movement is not None and transport_stream is not None:
                            for iteration in range(len(movement)):
                                transport_writer.writerow({'index': index, 'case': row['case'], 'trial': row['trial'],
                                                       'iteration': iteration+1,
                                                       'mean_displacement_m': float(movement[iteration].mean()),
                                                       'max_displacement_m': float(movement[iteration].max()),
                                                       'step': record['diagnostics']['step_trace'][iteration],
                                                       'maximum_direction': record['diagnostics']['maximum_direction_trace'][iteration]})
                rows.append(row)
            done += 1
            progress.update(done, total)
    if missing and not args.allow_partial:
        raise RuntimeError(f'Missing {len(missing)} results; complete the run before summary')
    if not rows:
        raise RuntimeError('No results to summarise')
    overview, calibration, failures, pairs, intervals = aggregate(rows, config)
    extra = {}
    if config.get('design', {}).get('scan_parameter') == 'epsilon_mrad':
        extra = precision_diagnostics(rows, calibration, config)
        representatives = config['statistics']['representative_epsilon_mrad']
        extra['representative_results'] = [
            {key: r[key] for key in ('case', 'epsilon_mrad', 'method', 'scored', 'rmse_m',
                                     'coverage_95', 'mean_volume_95_m3') if key in r}
            for r in overview if r['population'] == 'common_success'
            and r.get('epsilon_mrad') in representatives]
    output.mkdir(parents=True, exist_ok=False)
    for filename, values in (('per_trial', rows), ('overview', overview), ('coverage_curve', calibration),
                             ('failure_counts', failures), ('paired_trials', pairs),
                             ('paired_nll', intervals)):
        write_csv(output / (filename+'.csv'), values)
    for filename, values in extra.items():
        write_csv(output/(filename+'.csv'), values)
    if transport_stream is not None:
        transport_stream.seek(0)
        with (output / 'svn_transport.csv').open('x', encoding='utf-8', newline='') as stream:
            shutil.copyfileobj(transport_stream, stream)
        transport_stream.close()
    artifacts = {str(path.relative_to(output)): file_hash(path) for path in sorted(output.rglob('*')) if path.is_file()}
    write_json(output / 'manifest.json', {'config_id': config_id(config), 'config': config, 'runtime': runtime,
               'result_manifest': result_manifest, 'record_sha256': hashes, 'missing': missing,
               'partial': bool(missing), 'coverage_ci': '95% Wilson interval across independent trials',
               'bootstrap': config.get('statistics', {}), 'artifact_sha256': artifacts,
               'plots_generated': False,
               'evaluation_elapsed_s': perf_counter()-started,
               'population_note': 'Gaussian scores conditional on success; common-success uses identical trial subsets. All-present successful-and-covered includes failures as zero; all-planned also includes missing as zero. Coordinate marginal CDF comparisons do not certify joint recovery.',
               'evaluation_note': config.get('statistics', {}).get('interpretation'),
               'runtime_note': 'Algorithm elapsed_s includes initialization and output moments; excludes file I/O, statistical analysis, reference integration and plotting.'})
    print(f'Summary: {output}; missing={len(missing)}; no plots generated', flush=True)


if __name__ == '__main__':
    main()
