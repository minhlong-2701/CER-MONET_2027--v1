"""Reproduce the disclosed arithmetic-validation and planned inference workflow."""
import json
import subprocess
import sys
from pathlib import Path
from review_mixed_arithmetic_verify import ROOT, sha

record = ROOT/'results/review_mixed_arithmetic/summary.json'
if record.exists():
    d = json.loads(record.read_text())
    assert d['passed'] and d['cases']==90 and d['score_arrays']==5760
    assert d['source_sha256']==sha(Path(__file__).with_name('review_mixed_arithmetic_verify.py'))
    for path, digest in d['inputs'].items():
        assert sha(path)==digest
    print('Preserving verified complete arithmetic audit', flush=True)
else:
    subprocess.run([sys.executable,'src/review_mixed_arithmetic_verify.py'],cwd=ROOT,check=True)
for args in [['src/review_mixed_refine_stats_v2.py'],
             ['src/review_mixed_refine_stats_v2.py','--float64'],
             ['src/review_mixed_precision_compare.py'],
             ['src/review_mixed_refine_render.py']]:
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)
