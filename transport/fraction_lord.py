"""Submit individual trials to Slurmlord's shared Work Queue executor."""
from concurrent.futures import as_completed
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from lord import Pool, slurm, uconn
from lord.daemon.driver import current
from fraction_plan import GRID

POOL = Pool("fraction", executor="workqueue", partition=uconn.GENERAL,
            cores_per_node=32, mem_per_node=128, pending=uconn.CPU_PENDING,
            max_blocks=64, walltime="01:25:00", max_task_minutes=75)
REQUEST = dict(cores=1, memory=4096, disk=128, gpus=0)


def finished(log, smoke):
    try:
        rows = log.read_bytes().splitlines()
        last = json.loads(rows[-1])
        return last["task"] == int(log.stem) and last["event"] == ("smoke" if smoke else "done")
    except (FileNotFoundError, IndexError, KeyError, ValueError):
        return False


@slurm(pool=POOL, resources=REQUEST)
def trial(python, data, log, smoke):
    # Work Queue can redeliver an individual task after a worker disconnect.
    with log.with_suffix(".out").open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if finished(log, smoke):
            return
        if log.exists():
            log.rename(log.with_suffix(f".{uuid4().hex}.partial"))
        task = int(log.stem)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                   PYTHONNOUSERSITE="1")
        env.pop("PYTHONPATH", None)
        if smoke:
            cmd = [python, "-u", "fraction.py", str(task), str(log.parent), str(data), "--smoke"]
        else:
            time.sleep((task * 37) % 60)
            cmd = ["bash", "fraction_trial.sh", str(task)]
        subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=72 * 60)
        if not finished(log, smoke):
            raise RuntimeError(f"Missing final event in {log}")


def main(python, out, data, smoke=False):
    # Asynchronous submission avoids 2,048 waiting driver threads. The per-trial
    # terminal event is the restart record, independent of worker placement.
    engine = current().engine
    ids = (0, 1, 8, 9, 16, 17, 24, 25) if smoke else range(len(GRID))
    logs = [Path(out) / f"{i:04d}.jsonl" for i in ids]
    missing = [log for log in logs if not finished(log, smoke)]
    print(f"Trials to run: {len(missing)}", flush=True)
    failed = []
    width = 2 if smoke else len(GRID)
    for start in range(0, len(missing), width):
        calls = {}
        for log in missing[start:start+width]:
            if engine.draining:
                engine.interrupted = True
                break
            calls[engine.executor.submit(trial, python, data, log, smoke)] = log.stem
        for call in as_completed(calls):
            try:
                call.result()
            except Exception as exc:
                print(f"{calls[call]} failed: {exc!r}", flush=True)
                failed.append(calls[call])
        if engine.draining:
            engine.interrupted = True
            break
    if failed:
        raise RuntimeError(f"Failed trials {failed}, see individual .out files")


if __name__ == "__main__":
    main(*sys.argv[1:4], smoke=sys.argv[4:] == ["--smoke"])
