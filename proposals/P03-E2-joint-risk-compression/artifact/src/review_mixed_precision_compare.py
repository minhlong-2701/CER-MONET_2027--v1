"""Compare all planned inference results across score arithmetic precisions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/review_mixed_refine_eval'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
inputs = {}; records = {}
for name, expected, pcol in [('comparisons', 104, 'p_holm_104'),
                              ('mechanism_comparisons', 12, 'p_holm_12')]:
    paths = [OUT/f'{name}.csv', OUT/'float64_sensitivity'/f'{name}.csv']
    a, b = [pd.read_csv(p) for p in paths]
    assert len(a) == expected and len(b) == expected
    assert a[['dataset','target','baseline']].equals(b[['dataset','target','baseline']])
    inputs.update({str(p):sha(p) for p in paths})
    records[name] = dict(comparisons=expected,
        changed_successes=int((a.success != b.success).sum()),
        changed_fair_directions=int((np.sign(a.diff_fair) != np.sign(b.diff_fair)).sum()),
        changed_plugin_directions=int((np.sign(a.diff_plugin) != np.sign(b.diff_plugin)).sum()),
        maximum_effect_change=float(abs(a.diff_fair-b.diff_fair).max()),
        maximum_interval_endpoint_change=float(np.max(np.abs(a[['lo','hi']].to_numpy()-b[['lo','hi']].to_numpy()))),
        maximum_adjusted_p_change=float(abs(a[pcol]-b[pcol]).max()))
for path in [OUT/'summary.json', OUT/'float64_sensitivity/summary.json']:
    inputs[str(path)] = sha(path)
a, b = [json.loads(path.read_text()) for path in [OUT/'summary.json', OUT/'float64_sensitivity/summary.json']]
assert a['score_precision']=='stored_float32' and b['score_precision']=='float64'
assert a['source_sha256']==b['source_sha256']==sha(Path(__file__).with_name('review_mixed_refine_stats_v2.py'))
result = dict(records=records,
    same_required_baseline_decisions=a['required_baselines_pass_by_dataset']==b['required_baselines_pass_by_dataset'],
    same_original_goal_decision=a['original_goal_supported_in_followup']==b['original_goal_supported_in_followup'],
    inputs=inputs,source_sha256=sha(__file__),
    scope='All 104 primary and 12 secondary planned comparisons; same archived probabilities and resampling, different arithmetic precision only.')
(OUT/'precision_sensitivity.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='inputs'},indent=2))
