"""Decomposição do tempo por etapa com multiprocessing (fork), serialização explícita.

Pai: pickle.dumps do lote (serializa) -> envia bytes. Worker: pickle.loads (desserializa),
decode (SMILES->Mol ou bytes->Mol), computa, serializa o resultado. Relógio
time.monotonic() (CLOCK_MONOTONIC, comum a todos os processos no Linux) mede
a transferência de ida (pai->worker) e de volta. O nº de lotes em voo é limitado
ao nº de workers, para que a transferência não inclua espera em fila.
Uso: python bench_breakdown.py SMILES_FILE OUT.jsonl
"""
import json, multiprocessing as mp, pickle, sys, threading, time
from common import WORKLOADS, decode, done_keys, env_info, load_smiles, prepare, run_key

_WL = _T = None
def _init(wl, t):
    global _WL, _T
    _WL, _T = WORKLOADS[wl], t

def _btask(payload, t_send):
    t_recv = time.monotonic()
    a = time.perf_counter(); items = pickle.loads(payload); b = time.perf_counter()
    mols = [decode(_T, x) for x in items]; c = time.perf_counter()
    res = [_WL(m) for m in mols]; d = time.perf_counter()
    out = pickle.dumps(res, protocol=5); e = time.perf_counter()
    return {"t_send": t_send, "t_recv": t_recv, "deser": b - a, "decode": c - b,
            "compute": d - c, "res_ser": e - d, "t_done": time.monotonic(),
            "n": len(items), "out": out}

def run(wl, transport, data, workers, chunk):
    batches = [data[i:i + chunk] for i in range(0, len(data), chunk)]
    recs, sem = [], threading.Semaphore(workers)
    ser_total, payload_bytes = 0.0, 0
    def cb(r):
        r["t_back"] = time.monotonic(); r["res_bytes"] = len(r.pop("out"))
        recs.append(r); sem.release()
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_init, initargs=(wl, transport)) as pool:
        pool.map(abs, range(workers * 4))
        t0 = time.perf_counter()
        for b in batches:
            sem.acquire()
            a = time.perf_counter(); payload = pickle.dumps(b, protocol=5)
            ser_total += time.perf_counter() - a; payload_bytes += len(payload)
            pool.apply_async(_btask, (payload, time.monotonic()), callback=cb)
        for _ in range(workers):
            sem.acquire()
        wall = time.perf_counter() - t0
    n = len(data)
    S = lambda k: sum(r[k] for r in recs)
    return {"wall": wall, "n": n,
            "ser_us": ser_total / n * 1e6,
            "ipc_in_us": sum(r["t_recv"] - r["t_send"] for r in recs) / n * 1e6,
            "deser_us": S("deser") / n * 1e6, "decode_us": S("decode") / n * 1e6,
            "compute_us": S("compute") / n * 1e6, "res_ser_us": S("res_ser") / n * 1e6,
            "ipc_out_us": sum(r["t_back"] - r["t_done"] for r in recs) / n * 1e6,
            "payload_bytes_per_mol": payload_bytes / n,
            "res_bytes_per_mol": S("res_bytes") / n,
            "parent_busy_frac": ser_total / wall,
            "us_per_mol": wall / n * 1e6}

def main():
    smi_file, out = sys.argv[1], sys.argv[2]
    plan = {"morgan": 50000, "desc": 8000}
    done = done_keys(out)
    with open(out, "a") as fh:
        if not done:
            fh.write(json.dumps({"kind": "env", **env_info()}) + "\n")
        for wl, n in plan.items():
            smiles = load_smiles(smi_file, n)
            for t in ["mol", "smiles", "bytes"]:
                data = prepare(t, smiles)
                for w in [1, 4]:
                    for chunk in [16, 128, 1024]:
                        for rep in range(3):
                            if run_key({"kind": "breakdown", "workload": wl, "transport": t,
                                        "workers": w, "chunk": chunk, "rep": rep}) in done:
                                continue
                            r = run(wl, t, data, w, chunk)
                            fh.write(json.dumps({"kind": "breakdown", "workload": wl, "transport": t,
                                                 "workers": w, "chunk": chunk, "rep": rep, **r}) + "\n")
                            fh.flush()
                            print(wl, t, w, chunk, rep, f"{r['us_per_mol']:.1f}", flush=True)

if __name__ == "__main__":
    main()
