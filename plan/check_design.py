"""Generate the proposed run list and check scheduling arithmetic, without training.
Run from any directory with Python 3.12. No external dependencies or data required.
"""
import argparse
import csv
from pathlib import Path
from datetime import date

HERE = Path(__file__).resolve().parent
HORIZON = 6
DATASETS = ("synth_gauss", "synth_t4", "electricity", "etth2")
BLOCKS = ("stop", "probe_map", "allocation_search", "allocation_rank",
          "refinement_map", "refinement_updates", "select", "final_map")
MODEL_SEEDS = range(10, 20)
HISTORY_BASE = (71000, 72000)
PATH_BASE = (81000, 82000)
CER_ARMS = ("Generic", "TeacherEvent", "ObservedEvent", "Mix25", "Mix50", "Mix75")
FAMILIES = ("observed", "teacher", "allocation")
def eh(y, m=1):
    return 24 * (date(y, m, 1) - date(2012, 1, 1)).days
BORDERS = {
    "synth_gauss": (9000, 12000, 15000),
    "synth_t4": (9000, 12000, 15000),
    "electricity": (eh(2014), eh(2014, 7), eh(2015)),
    "etth2": (12 * 720, 16 * 720, 20 * 720),
}

def origins(dataset):
    """0-based, inclusive t. Targets t+1 through t+6. Reserve six origins between roles."""
    v, test, n = BORDERS[dataset]
    cuts = [0] + [v + (test-v)*i//8 for i in range(9)] + [n]
    prev = None
    for role, a, b in zip(("train", *BLOCKS, "test"), cuts[:-1], cuts[1:], strict=True):
        first = max(167, a)
        last = b - 1 - HORIZON
        assert first <= last and a <= first + 1 and last + HORIZON < b
        if prev is not None:
            assert first - prev - 1 == HORIZON
            assert prev + HORIZON < first + 1
        prev = last
        yield dict(dataset=dataset, role=role, row_start=a, row_stop_exclusive=b,
                   first_origin=first, last_origin=last, eligible_origins=last-first+1)

def schedule():
    """Paired stream seeds are shared across methods and allocations within a run."""
    used, paths_all = set(), set()
    for d, name in enumerate(DATASETS):
        paths = tuple(range(PATH_BASE[d], PATH_BASE[d]+16)) if d < 2 else ()
        assert not paths_all.intersection(paths)
        paths_all.update(paths)
        for r, model in enumerate(MODEL_SEEDS):
            hist = HISTORY_BASE[d] + r if d < 2 else None
            base = 1000000 + d*100000 + r*1000
            # For each allocation, CER uses common slot zero, both endpoints use slots 0..5.
            batch = [base+j for j in range(6)]
            event = [base+10+j for j in range(6)]
            val = [base+20, base+21]
            test = [base+100+j for j in range(len(paths) or 1)]
            rngs = batch + event + val + test + ([hist] if hist is not None else [])
            assert not used.intersection(rngs) and len(set(rngs)) == len(rngs)
            used.update(rngs)
            policies = [tuple((arm,0) for arm in CER_ARMS)]
            policies.extend(tuple((arm,j) for j in range(6)) for arm in CER_ARMS[1:3])
            assert [len(set(g)) for g in policies] == [6,6,6]
            assert len(set().union(*policies)) == 16  # two identical fits can be shared
            yield dict(dataset=name, model_seed=model, history_seed=hist,
                       electricity_draw_seed=2027 if name=="electricity" else None,
                       n_cases=len(test), test_path_seeds=" ".join(map(str,paths)),
                       batch_seeds=" ".join(map(str,batch)), event_seeds=" ".join(map(str,event)),
                       validation_seeds=" ".join(map(str,val)), test_draw_seeds=" ".join(map(str,test)))
    assert not used.intersection(paths_all)
    assert not paths_all.intersection(set(range(20000,20008)) | set(range(21000,21008)))

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", type=Path, help="New output directory for two planning CSVs")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled. Run Python without -O.")
    rows, spans = list(schedule()), [r for ds in DATASETS for r in origins(ds)]
    assert len(rows)==40 and len(spans)==40
    assert len({(r['dataset'],r['model_seed']) for r in rows})==40
    assert sum(r["n_cases"] for r in rows)==340
    for ds in DATASETS:
        jobs=[r for r in rows if r['dataset']==ds]
        assert len(jobs)==10 and len({r['test_path_seeds'] for r in jobs})==1
        assert len({r['history_seed'] for r in jobs})==(10 if ds.startswith("synth") else 1)
    sizes=[len(DATASETS)*n for n in (1,1,4)]
    assert sizes==[4,4,16]
    if args.write:
        args.write.mkdir(exist_ok=False, parents=True)
        for filename, records in [("planned-runs.csv",rows), ("planned-origins.csv",spans)]:
            with (args.write/filename).open('x', newline='',encoding='utf-8') as out:
                writer=csv.DictWriter(out,fieldnames=list(records[0]),lineterminator='\n')
                writer.writeheader()
                writer.writerows(records)
    print("Design checks passed. 40 dataset-seed runs, 340 run-path or run-stream cases.")
    print("Six eligible fits per policy per allocation. Holm families:",dict(zip(FAMILIES,sizes)))
    print("No data loaded, model trained, or hardware benchmarked.")
if __name__ == "__main__":
    main()
