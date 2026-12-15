"""Compara Dask distributed e Ray com lotes de moléculas (mol/smiles/bytes).
Uso: python bench_frameworks.py SMILES_FILE OUT.jsonl [dask|ray ...]
"""
import json, logging, sys, time, warnings
from common import WORKLOADS, MemSampler, decode, done_keys, env_info, load_smiles, prepare, run_key
DONE = set()
warnings.filterwarnings("ignore")

def batch_task(batch, wl, t):
    f = WORKLOADS[wl]
    return [f(decode(t, x)) for x in batch]

PLAN = {"morgan": 50000, "desc": 8000}
WORKERS, CHUNKS, REPS, TRANSPORTS = [1, 2, 4], [128, 1024], 3, ["mol", "smiles", "bytes"]

def bench_dask(emit, smi_file):
    from dask.distributed import Client, LocalCluster
    for w in WORKERS:
        cluster = LocalCluster(n_workers=w, threads_per_worker=1, processes=True,
                               dashboard_address=None, silence_logs=logging.ERROR)
        client = Client(cluster)
        client.gather(client.map(abs, range(w * 4), pure=False))
        for wl, n in PLAN.items():
            smiles = load_smiles(smi_file, n)
            for t in TRANSPORTS:
                data = prepare(t, smiles)
                for c in CHUNKS:
                    batches = [data[i:i + c] for i in range(0, n, c)]
                    for r in range(REPS):
                        if run_key(dict(kind="dask", workload=wl, transport=t, workers=w, chunk=c, rep=r)) in DONE:
                            continue
                        with MemSampler() as mem:
                            t0 = time.perf_counter()
                            futs = client.map(batch_task, batches, wl=wl, t=t, pure=False)
                            res = client.gather(futs)
                            wall = time.perf_counter() - t0
                        assert sum(map(len, res)) == n
                        del futs, res
                        emit(kind="dask", workload=wl, transport=t, n=n, workers=w, chunk=c,
                             rep=r, wall=wall, us_per_mol=wall / n * 1e6, **mem.as_dict())
                        print("dask", wl, t, w, c, r, f"{wall/n*1e6:.1f}", flush=True)
        client.close(); cluster.close()

def bench_ray(emit, smi_file):
    import ray
    for w in WORKERS:
        ray.init(num_cpus=w, object_store_memory=2 * 2**30, include_dashboard=False,
                 logging_level=logging.ERROR, log_to_driver=False)
        rt = ray.remote(batch_task)
        ray.get([rt.remote([], "morgan", "mol") for _ in range(w * 4)])
        for wl, n in PLAN.items():
            smiles = load_smiles(smi_file, n)
            for t in TRANSPORTS:
                data = prepare(t, smiles)
                for c in CHUNKS:
                    batches = [data[i:i + c] for i in range(0, n, c)]
                    for r in range(REPS):
                        if run_key(dict(kind="ray", workload=wl, transport=t, workers=w, chunk=c, rep=r)) in DONE:
                            continue
                        with MemSampler(match="ray::") as mem:
                            t0 = time.perf_counter()
                            res = ray.get([rt.remote(b, wl, t) for b in batches])
                            wall = time.perf_counter() - t0
                        assert sum(map(len, res)) == n
                        emit(kind="ray", workload=wl, transport=t, n=n, workers=w, chunk=c,
                             rep=r, wall=wall, us_per_mol=wall / n * 1e6, **mem.as_dict())
                        print("ray", wl, t, w, c, r, f"{wall/n*1e6:.1f}", flush=True)
        ray.shutdown()

def main():
    smi_file, out = sys.argv[1], sys.argv[2]
    which = sys.argv[3:] or ["dask", "ray"]
    DONE.update(done_keys(out))
    with open(out, "a") as fh:
        def emit(**kw):
            fh.write(json.dumps(kw) + "\n"); fh.flush()
        if not DONE:
            emit(kind="env", **env_info())
        if "dask" in which: bench_dask(emit, smi_file)
        if "ray" in which: bench_ray(emit, smi_file)

if __name__ == "__main__":
    main()
