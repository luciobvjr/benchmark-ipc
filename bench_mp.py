"""Benchmark ponta a ponta com multiprocessing.Pool (fork), serial e threads C++.

Varia: carga (morgan/desc/embed), transporte (mol/smiles/bytes/cow),
nº de workers e chunksize. Grava uma linha JSON por execução.
Uso: python bench_mp.py SMILES_FILE OUT.jsonl [morgan|desc|embed ...] [--quick]
Retoma de onde parou: execuções já gravadas em OUT.jsonl são puladas.
"""
import json, multiprocessing as mp, sys, time
from common import (WORKLOADS, MemSampler, decode, done_keys, env_info, load_smiles, prepare,
                    run_key, _mfpgen)

_WL = _T = _DATA = None

def _init(wl, t):
    global _WL, _T
    _WL, _T = WORKLOADS[wl], t

def _task(x):
    return _WL(decode(_T, x))

def _task_cow(i):
    return _WL(_DATA[i])

def _noop(x):
    return x

def run_pool(wl, transport, data, workers, chunk):
    global _DATA
    ctx = mp.get_context("fork")
    if transport == "cow":
        _DATA = data           # herdado pelos workers via fork
        items, fn = range(len(data)), _task_cow
    else:
        _DATA = None
        items, fn = data, _task
    with ctx.Pool(workers, initializer=_init, initargs=(wl, transport)) as pool:
        pool.map(_noop, range(workers * 4))          # aquecimento
        with MemSampler() as mem:
            t0 = time.perf_counter()
            res = list(pool.imap(fn, items, chunksize=chunk))
            wall = time.perf_counter() - t0
    assert len(res) == len(data)
    return wall, mem.as_dict()

def run_serial(wl, transport, data):
    f = WORKLOADS[wl]
    t0 = time.perf_counter()
    for x in data:
        f(decode(transport, x))
    return time.perf_counter() - t0

def run_threads(data, workers):
    t0 = time.perf_counter()
    _mfpgen().GetFingerprints(data, numThreads=workers)
    return time.perf_counter() - t0

PLAN = {
    #        N      workers       chunks                 reps
    "morgan": (50000, [1, 2, 3, 4], [1, 16, 128, 1024], 3),
    "desc":   (8000,  [1, 2, 3, 4], [1, 16, 128],       3),
    "embed":  (400,   [1, 2, 3, 4], [1, 8],             2),
}
TRANSPORTS = ["mol", "smiles", "bytes", "cow"]

def main():
    smi_file, out = sys.argv[1], sys.argv[2]
    quick = "--quick" in sys.argv
    done = done_keys(out)
    only = [a for a in sys.argv[3:] if not a.startswith("--")]
    with open(out, "a") as fh:
        def emit(**kw):
            fh.write(json.dumps(kw) + "\n"); fh.flush()
        def todo(**kw):
            return run_key(kw) not in done
        if not done:
            emit(kind="env", **env_info())
        for wl, (n, wlist, chunks, reps) in PLAN.items():
            if quick:
                n, wlist, chunks, reps = max(n // 20, 20), [2], chunks[-1:], 1
            if only and wl not in only:
                continue
            smiles = load_smiles(smi_file, n)
            for t in TRANSPORTS:
                data = prepare(t, smiles)
                if t != "cow":
                    for r in range(reps):
                        if not todo(kind="serial", workload=wl, transport=t, rep=r):
                            continue
                        wall = run_serial(wl, t, data)
                        emit(kind="serial", workload=wl, transport=t, n=n, rep=r, wall=wall,
                             us_per_mol=wall / n * 1e6)
                for w in wlist:
                    for c in chunks:
                        for r in range(reps):
                            if not todo(kind="mp", workload=wl, transport=t, workers=w, chunk=c, rep=r):
                                continue
                            wall, mem = run_pool(wl, t, data, w, c)
                            emit(kind="mp", workload=wl, transport=t, n=n, workers=w, chunk=c,
                                 rep=r, wall=wall, us_per_mol=wall / n * 1e6, **mem)
                            print(wl, t, w, c, r, f"{wall/n*1e6:.1f} us/mol", flush=True)
                if wl == "morgan" and t == "mol":
                    for w in wlist:
                        for r in range(reps):
                            if not todo(kind="threads", workload=wl, transport="mol", workers=w, rep=r):
                                continue
                            wall = run_threads(data, w)
                            emit(kind="threads", workload=wl, transport="mol", n=n, workers=w,
                                 rep=r, wall=wall, us_per_mol=wall / n * 1e6)

if __name__ == "__main__":
    main()
