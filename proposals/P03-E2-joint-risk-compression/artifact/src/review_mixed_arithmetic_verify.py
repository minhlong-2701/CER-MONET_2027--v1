"""Independent bounded-roundoff audit; retain the original fixed-tolerance failures."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/review_mixed_refine_eval'
OUT = ROOT / 'results/review_mixed_arithmetic'
PLAN = ROOT / 'protocols/review_mixed_arithmetic_validation.md'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
U = 2.**-24
gamma = lambda k: k * U / (1 - k * U)


def bounds(n):
    g = gamma(3); m = 1 / (4 * 1599)
    e = g * (1 + m) + U * (1 + g) * (1 + m)
    return dict(plugin=g + gamma(n) * (1 + g) + 1e-14,
                fair=e + gamma(n) * (1 + m + e) + 1e-14)


def exact64(p, y):
    p = p.astype(np.float64)
    event = (p - y)**2
    return dict(plugin=event.mean(1), fair=(event - p * (1 - p) / 1599).mean(1))


def main():
    assert not (OUT / 'summary.json').exists(), 'Preserve completed validation'
    inputs = {str(PLAN): sha(PLAN)}; rows = []; scalar_checks = 0; scalar_error = 0.
    original_failures = []; maximum = 0.; maximum_fraction = 0.; cases = 0
    # Synthetic arithmetic check uses edge probabilities and a fixed random stream.
    rng = np.random.default_rng(73291)
    for n in [1, 2, 7, 31, 64, 127]:
        p = (rng.integers(0, 1601, (100, n)) / 1600).astype(np.float32)
        y = rng.integers(0, 2, (100, n)).astype(bool)
        hi = exact64(p, y)
        low = dict(plugin=((p-y)**2).mean(1), fair=((p-y)**2-p*(1-p)/1599).mean(1))
        for key in low:
            assert np.max(np.abs(low[key]-hi[key])) <= bounds(n)[key]
    for ds in ['synth_gauss', 'synth_t4', 'electricity', 'etth1']:
        for seed in range(5):
            for path in (range(8) if ds.startswith('synth') else [-1]):
                stem = DATA / f'{ds}_s{seed}_test_p{path}'
                archive = stem.with_suffix('.npz'); meta_path = stem.with_suffix('.json')
                meta = json.loads(meta_path.read_text())
                assert meta['endpoint_control_arrays_bit_exact']
                digest = sha(archive); assert digest == meta['probability_archive_sha256']
                inputs.update({str(archive): digest, str(meta_path): sha(meta_path)})
                with np.load(archive) as z:
                    y = z['observations']; assert y.dtype == np.bool_
                    names = [key[:-6] for key in z.files if key.endswith('|probs')]
                    assert len(names) == 32
                    for name in names:
                        p = z[name+'|probs']; assert p.dtype == np.float32
                        assert p.shape == y.shape and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
                        counts = np.rint(p.astype(float)*1600)
                        assert np.array_equal((counts/1600).astype(np.float32), p), (stem, name, 'count grid')
                        lo = dict(plugin=((p-y)**2).mean(1), fair=((p-y)**2-p*(1-p)/1599).mean(1))
                        hi = exact64(p, y); limits = bounds(p.shape[1])
                        for metric in ['plugin', 'fair']:
                            stored = z[name+'|'+metric]
                            assert np.array_equal(lo[metric], stored), (stem, name, metric, 'float32 replay')
                            differences = np.abs(hi[metric]-stored)
                            error = float(differences.max()); fraction = error / limits[metric]
                            assert error <= limits[metric], (stem, name, metric, error, limits[metric])
                            maximum = max(maximum, error); maximum_fraction = max(maximum_fraction, fraction)
                            failed = int(np.sum(differences >= 2e-7))
                            row = dict(case=stem.name, config=name, metric=metric, origins=len(p),
                                       max_error=error, derived_bound=limits[metric],
                                       original_tolerance_failing_origins=failed, replay_bit_exact=True)
                            rows.append(row)
                            if failed: original_failures.append(row)
                            for index in sorted({0, len(p)-1, int(differences.argmax())}):
                                terms = []
                                for probability, event in zip(p[index], y[index]):
                                    probability = float(probability)
                                    value = (probability-float(event))**2
                                    if metric == 'fair': value -= probability*(1-probability)/1599
                                    terms.append(value)
                                value = math.fsum(terms)/len(terms)
                                err = abs(value-float(hi[metric][index])); assert err < 1e-14
                                scalar_error = max(scalar_error, err); scalar_checks += 1
                cases += 1
                print('ARITHMETIC VERIFIED', cases, '/ 90', stem.name, flush=True)
    assert cases == 90 and len(rows) == 5760
    OUT.mkdir(exist_ok=True)
    (OUT/'checks.json').write_text(json.dumps(rows, indent=2)+'\n')
    (OUT/'original_tolerance_failures.json').write_text(json.dumps(original_failures, indent=2)+'\n')
    new_names = {'BlendSelected@3','BlendOnly@3','BlendGeneric@3','BlendTeacher@3','BlendObserved@3','Blend25@3','Blend50@3','Blend75@3'}
    summary = dict(passed=True, cases=cases, configurations_per_case=32, score_arrays=len(rows),
                   new_configuration_score_arrays=sum(r['config'] in new_names for r in rows),
                   original_fixed_tolerance=2e-7, original_fixed_tolerance_passed=not original_failures,
                   original_tolerance_failing_arrays=len(original_failures),
                   original_tolerance_failing_new_arrays=sum(r['config'] in new_names for r in original_failures),
                   original_tolerance_failing_origins=sum(r['original_tolerance_failing_origins'] for r in original_failures),
                   maximum_float64_discrepancy=maximum, maximum_fraction_of_derived_bound=maximum_fraction,
                   derived_bounds_for_31_events=bounds(31), all_float32_replays_bit_exact=True,
                   scalar_fsum_checks=scalar_checks, maximum_scalar_error=scalar_error,
                   inputs=inputs, source_sha256=sha(__file__),
                   checks_sha256=sha(OUT/'checks.json'), failures_sha256=sha(OUT/'original_tolerance_failures.json'),
                   scope='Numerical verification after a preserved fixed-tolerance failure; no model, selection, endpoint archive, comparison family or scientific threshold changed.')
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='inputs'}, indent=2))


if __name__ == '__main__':
    main()
