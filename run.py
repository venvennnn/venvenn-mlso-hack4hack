#!/usr/bin/env python3
"""Reproduce the submission end to end from the five competition CSV files.

    python run.py --data data --out output           full training from raw data (about 30-45 min, 2 CPU cores, 8 GB RAM)
    python run.py --data data --out output --quick   rebuild from the saved probabilities (under a minute)

Writes SuperOver-V21.csv and SuperOver-V14.csv to the output folder. --quick also writes SuperOver-V21-first.csv."""
import argparse, os, shutil, subprocess, sys, time
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ["train.csv", "test.csv", "players.csv", "venues.csv", "teams.csv"]
REFERENCE = {"SuperOver-V21.csv": "b7f14af4e341e29c6d3e1cfb949ff80e93d9508016882bce53e18fa05ecfa619",
             "SuperOver-V14.csv": "b175c611519c7cf13e05d9153fb9b47cae14ddcbb53236bbf6279a4ab9eb2b1e",
             # V21 trained earlier on 21 Dec, with one step run under newer library versions (177 of 30,000 rows differ)
             "SuperOver-V21-first.csv": "dfd07e569503ead20b35ec3d0b59e0c602e3b9978da3bf0d10fa1ad61dd5177f"}

def stage(work, *jobs):
    """Run one or two scripts side by side and stop on the first failure."""
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    t0 = time.time(); running = []
    for job in jobs:
        log = work / ("log_" + "_".join(map(str, job)).replace(".py", "") + ".txt")
        print("  running", *job, flush=True)
        running.append((job, log, subprocess.Popen([sys.executable, *map(str, job)], cwd=work, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)))
    for job, log, proc in running:
        if proc.wait() != 0:
            print(log.read_text()[-3000:]); raise SystemExit(f"FAILED: {' '.join(map(str, job))} (see {log})")
    print(f"  done in {time.time() - t0:.0f}s", flush=True)

def replay(work, out):
    import numpy as np, pandas as pd
    def decide(q):
        mass = q.sum(0); count = mass.copy(); hits = mass * .18
        for _ in range(45):
            den = count + mass; a = ((q - hits / den) / den).argmax(1)
            count = .8 * count + .2 * np.bincount(a, minlength=7)
            hits = .8 * hits + .2 * np.bincount(a, weights=q[np.arange(len(a)), a], minlength=7)
        return a
    t = pd.read_csv(work / "test.csv"); spin = t.field_plan.str.startswith("spin").values
    for v, saved in (("V21", "v21_raw_probs"), ("V14", "v14_probs"), ("V21-first", "v21_probs")):
        z = np.load(ROOT / "saved" / f"{saved}.npz"); q = z["q"]; assert (z["ids"] == t.id.values).all()
        a = decide(q); i = np.arange(len(a)); den = q.sum(0) + np.bincount(a, minlength=7); hit = np.bincount(a, weights=q[i, a], minlength=7)
        u = (q - hit / den) / den * len(a); k = np.argsort(-u, axis=1)[:, 1]; gap = u[i, a] - u[i, k]
        swap = (~spin & (a == 3) & (k == 5) & (gap < .27)) | ((t.wickets.values >= 7) & (a == 4) & (k == 0) & (gap < .06))
        pd.DataFrame({"id": t.id, "label": z["labels"][np.where(swap, k, a)]}).to_csv(work / f"SuperOver-{v}.csv", index=False, lineterminator="\n")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder with the five competition CSV files")
    ap.add_argument("--out", default="output"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); data, out = Path(a.data).resolve(), Path(a.out).resolve()
    missing = [f for f in FILES if not (data / f).exists()]
    if missing: raise SystemExit(f"Missing in {data}: {', '.join(missing)}")
    work = out / "work"; shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    for f in FILES: shutil.copy(data / f, work / f)
    t0 = time.time()
    if a.quick:
        replay(work, out)
    else:
        for f in (ROOT / "src").glob("*.py"): shutil.copy(f, work)
        print("1/5 base models"); stage(work, ["v10.py"])
        print("2/5 out-of-match scores"); stage(work, ["oof_run.py"])
        print("3/5 Bayesian player models")
        stage(work, ["bay3.py", 2024, "b"], ["bay3.py", 2025, "b"])
        stage(work, ["bay3.py", 2024, "x"], ["bay3.py", 2025, "x"])
        stage(work, ["f26.py", 2026, "b"], ["f26.py", 2026, "x"])
        stage(work, ["bay4.py", 2024, "e", 0], ["bay4.py", 2025, "e", 0])
        stage(work, ["bay4.py", 2026, "e", 0])
        print("4/5 V14 blend and decision"); stage(work, ["v14.py"])
        print("5/5 V21: LightGBM and neural net blend"); stage(work, ["v21.py"])
    import pandas as pd
    ids = pd.read_csv(data / "test.csv", usecols=["id"]).id
    for name, ref in REFERENCE.items():
        if not (work / name).exists(): continue
        shutil.copy(work / name, out / name); s = pd.read_csv(out / name)
        assert len(s) == len(ids) and s.id.equals(ids) and s.label.notna().all()
        same = sha256((out / name).read_bytes()).hexdigest() == ref
        print(f"{name}: {len(s)} rows, " + ("identical to our reference file" if same else "differs slightly from our reference file"))
    print(f"Finished in {(time.time() - t0) / 60:.1f} min. Files are in {out}")

if __name__ == "__main__":
    main()
