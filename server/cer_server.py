#!/usr/bin/env python3
"""Long and Huy | CER school server | Python 3.12, Linux.

python3.12 cer_server.py check       # verify and unpack the original ZIP, no pip
python3.12 cer_server.py stats       # CPU statistics only, no PyTorch
python3.12 cer_server.py replay      # check, pinned venv, smoke + CPU statistics
python3.12 cer_server.py gpu         # optional archived ETTh1 forward check
See --help for an offline wheelhouse or a preinstalled Python environment.
Uses the folder containing this script. Never trains or submits a scheduler job.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent
ARCHIVE = "CER-student-project-2026-12-12.zip"
EXPECTED = "a8539571a70d7822a7fefd641eaf3e29e68709f8e222de938317ccab11fa0f7c"
PROJECT = "P03-E2-joint-risk-compression"
LOG = None

def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def note(msg):
    print(msg, flush=True)
    if LOG is not None:
        print(msg, file=LOG, flush=True)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def run(cmd, cwd, label, cpu=True, private=False):
    env = os.environ.copy()
    for k in ("PYTHONOPTIMIZE","PYTHONPATH","PYTHONHOME","JERA_DATA_ROOT"):
        env.pop(k, None)
    env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    note(">>> " + label)
    start = time.monotonic()
    with subprocess.Popen([str(x) for x in cmd], cwd=cwd, env=env,
                          stdout=None if private else subprocess.PIPE,
                          stderr=None if private else subprocess.STDOUT,
                          text=True, errors="replace") as proc:
        if proc.stdout:
            for line in proc.stdout:
                note(line.rstrip())
        rc = proc.wait()
    need(rc==0, f"{label} failed with exit code {rc}. Check the output above.")
    note(f"{label} elapsed seconds = {time.monotonic()-start:.2f}")

def locate(folder):
    hits = [p.parent for p in folder.rglob("handoff.py")
            if (p.parent/"project.json").is_file() and (p.parent/"checksums.json").is_file()]
    need(len(hits)==1, "Expected one project root with handoff.py and checksums.json.")
    root = hits[0]
    info = json.loads((root/"project.json").read_text())
    need(info.get("short")=="e2" and info.get("project")==PROJECT, "Wrong project.")
    return root

def setup(archive):
    need(archive.is_file(), f"Missing {archive.name}. Supply the original ZIP or use --archive PATH.")
    note("Checking the 12 December ZIP against the Drive SHA256SUMS.txt ...")
    digest = sha(archive)
    need(digest == EXPECTED, f"Wrong ZIP checksum: {digest}. Stop and get the original student ZIP.")
    note("ZIP SHA-256 = "+digest)
    target = BASE/"snapshot"
    if not target.exists():
        with zipfile.ZipFile(archive) as z:
            total = sum(m.file_size for m in z.infolist())
            need(shutil.disk_usage(BASE).free > total, "Insufficient space for extraction.")
            for m in z.infolist():
                p = Path(m.filename)
                need(not p.is_absolute() and ".." not in p.parts, "Invalid ZIP member.")
            with tempfile.TemporaryDirectory(dir=BASE, prefix=".unpack-") as tmp:
                z.extractall(tmp)
                root = locate(Path(tmp))
                (Path(tmp)/".cer-zip").write_text(digest)
                (Path(tmp)/".cer-root").write_text(str(root.relative_to(tmp)))
                need(not target.exists(), "Another job created snapshot. Run again.")
                Path(tmp).rename(target)
    need((target/".cer-zip").is_file() and (target/".cer-zip").read_text()==digest,
         "Unrecognized snapshot. Use a new working folder.")
    root = target/(target/".cer-root").read_text()
    need(root.resolve().is_relative_to(target.resolve()), "Unexpected project path.")
    need(root.resolve()==locate(target).resolve(), "Snapshot root changed.")
    # Verify the packaged entry point and manifest before running any extracted code.
    with zipfile.ZipFile(archive) as z:
        for name in ("handoff.py","project.json","checksums.json","data-sources.json","requirements.txt"):
            key=(root/name).relative_to(target).as_posix()
            matches=[m for m in z.namelist() if Path(m).as_posix()==key]
            need(len(matches)==1 and (root/name).read_bytes()==z.read(matches[0]), "Changed "+name)
    for task in ("verify","data"):
        run([sys.executable,"handoff.py",task],root,task)
    return root

def environment(root, args, results):
    subset = args.mode=="stats"
    pins=(root/"requirements.txt").read_text().splitlines()
    if subset:
        pins=[x for x in pins if x.split("==")[0] in {"numpy","pandas"}]
        need(len(pins)==2,"Missing numpy/pandas pins.")
    (results/"pins.txt").write_text("\n".join(pins)+"\n")
    if args.python:
        py = Path(os.path.abspath(args.python))
        need(py.is_file(),"Missing interpreter. Use --python /path/to/python.")
    else:
        envdir = BASE/(".cer-stats" if subset else ".cer-venv")
        py = envdir/"bin"/"python"
        if not py.exists():
            run([sys.executable,"-m","venv",envdir],BASE,"create local venv")
        cmd=[py,"-m","pip","install","--disable-pip-version-check","--only-binary=:all:"]
        if args.wheelhouse:
            cmd += ["--no-index","--find-links",args.wheelhouse.resolve()]
        run(cmd+["-r",results/"pins.txt"],root,"install pinned wheels",private=True)
    # Pin public versions but allow local CPU/CUDA build suffixes.
    code = """import importlib.metadata as md,sys,json
from pathlib import Path
if sys.version_info[:2] != (3,12): raise SystemExit('Use Python 3.12')
versions={}
for row in Path(sys.argv[2]).read_text().splitlines():
    row=row.strip()
    if not row or row.startswith('#'): continue
    name,version=row.split('==')
    found=md.version(name)
    if found.split('+',1)[0]!=version: raise SystemExit(f'{name}: expected {version}, found {found}')
    versions[name]=found
print(json.dumps(versions,sort_keys=True))
Path(sys.argv[1]).write_text(json.dumps(versions,indent=2)+'\\n')
"""
    run([py,"-c",code,results/"versions.json",results/"pins.txt"],root,"check environment")
    return py

def replay(py,root,results,mode):
    stages=("smoke","statistics") if mode=="replay" else ("statistics",)
    for task in stages:
        run([py,"handoff.py",task],root,task)
    for label,count in [("primary",104),("secondary",12)]:
        src=root/"student-output"/(label+"-statistics.csv")
        with src.open(newline="") as handle:
            rows=list(csv.DictReader(handle))
        need(len(rows)==count and len({(r["dataset"],r["target"],r["baseline"]) for r in rows})==count,
             "Unexpected comparison count for "+label)
        shutil.copyfile(src,results/src.name)
    note(mode.upper()+" PASS | 90 archived cases | 104 primary | 12 secondary | no training")

def gpu_check(root, result):
    # This function runs only under the selected, version-checked project interpreter.
    import numpy as np
    import torch
    artifact=root/"proposals"/PROJECT/"artifact"
    sys.path.insert(0,str(artifact/"src"))
    import config as C
    import data as D
    import model as M
    need(torch.cuda.is_available(), "CUDA unavailable. Check the allocation, driver and approved PyTorch build.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    ds=D.load("etth1")
    train=ds["splits"]["train"]
    raw=ds["Y"][:train[-1]+C.HORIZON+1]
    X,_=D.windows(ds,train[:64],raw.mean(0),raw.std(0),L=48)
    folder=artifact/"results"/"review_mixed_refine"
    selected=json.loads((folder/"etth1_s0_selection.json").read_text())["selected"]
    need(sha(folder/selected["blob_file"])==selected["blob_sha256"],"Blob mismatch.")
    state=torch.load(folder/"etth1_s0_states.pt",weights_only=True,map_location="cpu")[selected["name"]]
    net=M.build("etth1",state["inp.weight"].shape[1],state["head_mu.weight"].shape[0],7)
    net.load_state_dict(state)
    net.eval()
    dev=torch.device("cuda:0")  # logical first device in the school-provided allocation
    with torch.inference_mode():
        x=torch.from_numpy(X)
        ref=net(x)
        torch.cuda.reset_peak_memory_stats(dev)
        net=net.to(dev)
        batch=x.to(dev)
        pred=net(batch)
        repeat=net(batch)
        torch.cuda.synchronize(dev)
        report={"device":torch.cuda.get_device_name(dev),"torch":str(torch.__version__),
                "cuda":torch.version.cuda,"selection":selected["name"],"origin_count":len(X),
                "peak_allocated_bytes":torch.cuda.max_memory_allocated(dev),
                "atol":1e-5,"rtol":1e-4,"outputs":{}}
        for name,a,b,c in zip(("mu","F","D"),ref,pred,repeat,strict=True):
            b,c=b.cpu(),c.cpu()
            report["outputs"][name]={"max_abs_error":(a-b).abs().max().item(),
                "repeat_equal":bool(torch.equal(b,c)),
                "close":bool(torch.allclose(a,b,rtol=1e-4,atol=1e-5)),
                "finite":bool(torch.isfinite(a).all() and torch.isfinite(b).all())}
    result.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    need(all(m["close"] and m["finite"] and m["repeat_equal"] for m in report["outputs"].values()),
         "GPU forward mismatch. Retain the report and investigate on CPU.")
    print("GPU FORWARD PASS | archived ETTh1, seed 0 | diagnostic only")

def main():
    global LOG
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode",choices=["check","stats","replay","gpu"])
    parser.add_argument("--archive",type=Path,default=BASE/ARCHIVE)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--wheelhouse",type=Path,help="Directory containing all required offline wheels")
    group.add_argument("--python",type=Path,help="Preinstalled, version-matched Python. No installation.")
    args=parser.parse_args()
    os.umask(0o077)
    need(sys.version_info[:2]==(3,12) and __debug__, "Run with Python 3.12, assertions enabled.")
    lock=(BASE/".cer.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A run already owns this working folder.")
    result=BASE/"runs"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+args.mode+"-"+str(os.getpid()))
    result.mkdir(parents=True)
    with (result/"run.log").open("w") as LOG:
        note("RUN = "+str(result))
        note(f"{platform.system()} {platform.machine()} | Python {platform.python_version()} | {args.mode}")
        note("launcher SHA-256 = "+sha(Path(__file__)))
        try:
            root=setup(args.archive.resolve())
            if args.mode!="check":
                if args.mode=="gpu":
                    need((BASE/"last-replay.txt").exists(),"Run replay successfully before gpu.")
                py=environment(root,args,result)
                if args.mode in ("replay","stats"):
                    replay(py,root,result,args.mode)
                else:
                    run([py,Path(__file__).resolve(),"--internal-forward",root,result/"gpu.json"],
                         root,"ETTh1 CPU and GPU forward comparison",cpu=False)
            else:
                note("CHECK PASS | archive and datasets")
            (result/"SUCCESS").write_text(args.mode+"\n")
            (BASE/("last-"+args.mode+".txt")).write_text(str(result)+"\n")
            note("Saved = "+str(result))
        except Exception as exc:
            note("STOP | "+str(exc))
            raise

if __name__=="__main__":
    try:
        if len(sys.argv)==4 and sys.argv[1]=="--internal-forward":
            gpu_check(Path(sys.argv[2]),Path(sys.argv[3]))
        else:
            main()
    except (OSError,RuntimeError,ValueError,zipfile.BadZipFile) as exc:
        sys.exit(str(exc))
