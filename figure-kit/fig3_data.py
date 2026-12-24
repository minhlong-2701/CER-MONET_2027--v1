"""Data step of Fig3: read the two recorded CSVs, check them, write what Fig3.tex plots. Standard library only."""
import csv
from pathlib import Path

D = Path(__file__).resolve().parent / "data"
SETS = ["synth_gauss", "synth_t4", "etth1", "electricity"]
ARMS = ["Generic", "TeacherEvent", "ObservedEvent", "Mix25", "Mix50", "Mix75"]
read = lambda name: list(csv.DictReader(open(D / name)))

choices, points = read("rewrite-target-choices.csv"), read("rewrite-mechanism-points.csv")
for rows in (choices, points):  # five seeds of every dataset, none dropped
    assert sorted((r["dataset"], r["seed"]) for r in rows) == sorted((d, str(s)) for d in SETS for s in range(5))
assert {r["arm"] for r in choices} <= set(ARMS)

bars, dots, means = [], ["x,y"], ["x,y"]
for i, d in enumerate(SETS):
    left = 0
    for arm in ARMS:
        n = sum(r["dataset"] == d and r["arm"] == arm for r in choices)
        if n:
            bars.append(rf"\seg{{{left}}}{{{left + n}}}{{{i}}}{{{arm}}}")  # drawn by \seg in Fig3.tex
            left += n
    assert left == 5
    ys = []
    for r in (r for r in points if r["dataset"] == d):
        y = 1e4 * (float(r["BlendOnly@3"]) - float(r["BlendObserved@3"]))
        assert abs(y - 1e4 * float(r["difference"])) < 1e-6
        ys.append(y)
        dots.append(f"{i + (int(r['seed']) - 2) * .08:.3f},{y:.4f}")
    means.append(f"{i},{sum(ys) / 5:.4f}")
for name, rows in (("bars.tex", bars), ("dots.csv", dots), ("means.csv", means)):
    (D / f"fig3-{name}").write_text("\n".join(rows) + "\n")
print("Fig3 data ok:", means[1:])
