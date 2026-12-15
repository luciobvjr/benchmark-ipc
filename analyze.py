"""Agrega resultados (mediana das repetições) e gera tabelas-resumo em results/summary_*.csv
e gráficos PNG em results/fig_*.png."""
import json, sys
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else "results"
def load(name):
    rows = [json.loads(l) for l in open(f"{R}/{name}")]
    return pd.DataFrame([r for r in rows if r["kind"] != "env"])

mp = load("mp.jsonl"); bd = load("breakdown.jsonl"); fw = load("frameworks.jsonl")
keys = ["kind", "workload", "transport", "workers", "chunk"]
def med(df, extra=()):
    cols = [c for c in ["us_per_mol", "peak_worker_uss_mb", "peak_worker_rss_mb",
                        "peak_children_uss_mb", *extra] if c in df]
    return df.groupby([k for k in keys if k in df], dropna=False)[cols].median().reset_index()

m = med(mp)
serial = m[m.kind == "serial"].set_index(["workload", "transport"])["us_per_mol"]
base = m[(m.kind == "serial") & (m.transport == "mol")].set_index("workload")["us_per_mol"]
m["speedup_vs_serial_mol"] = m.apply(lambda r: base[r.workload] / r.us_per_mol, axis=1)
m.to_csv(f"{R}/summary_mp.csv", index=False)

stage = ["ser_us", "ipc_in_us", "deser_us", "decode_us", "compute_us", "res_ser_us", "ipc_out_us",
         "payload_bytes_per_mol", "parent_busy_frac"]
b = med(bd, stage); b.to_csv(f"{R}/summary_breakdown.csv", index=False)
f = med(fw); f.to_csv(f"{R}/summary_frameworks.csv", index=False)

# ---- figuras
T = ["mol", "smiles", "bytes", "cow"]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, wl in zip(axes, ["morgan", "desc", "embed"]):
    best = m[(m.kind == "mp") & (m.workload == wl)].groupby(["transport", "workers"]).us_per_mol.min().reset_index()
    for t in T:
        d = best[best.transport == t]; ax.plot(d.workers, d.us_per_mol, marker="o", label=t)
    if wl == "morgan":
        th = m[(m.kind == "threads")]; ax.plot(th.workers, th.us_per_mol, "k--", label="threads C++")
    ax.axhline(base[wl], color="grey", lw=0.8); ax.set_title(f"{wl} (melhor chunk)")
    ax.set_xlabel("workers"); ax.set_ylabel("µs/mol"); ax.set_yscale("log")
axes[0].legend(); fig.tight_layout(); fig.savefig(f"{R}/fig_escalabilidade.png", dpi=110)

fig, ax = plt.subplots(figsize=(6, 4))
d = m[(m.kind == "mp") & (m.workload == "morgan") & (m.workers == 4)]
for t in T:
    x = d[d.transport == t]; ax.plot(x.chunk, x.us_per_mol, marker="o", label=t)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("chunksize"); ax.set_ylabel("µs/mol")
ax.set_title("Morgan, 4 workers"); ax.legend(); fig.tight_layout(); fig.savefig(f"{R}/fig_chunk.png", dpi=110)

fig, ax = plt.subplots(figsize=(8, 4))
x = b[(b.workers == 4) & (b.chunk == 128)]
parts = ["ser_us", "deser_us", "decode_us", "compute_us", "res_ser_us"]
lab = [f"{r.workload}/{r.transport}" for r in x.itertuples()]
bottom = [0] * len(x)
for p in parts:
    ax.bar(lab, x[p], bottom=bottom, label=p); bottom = [a + v for a, v in zip(bottom, x[p])]
ax.set_yscale("log"); ax.set_ylabel("µs/mol (CPU somada)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{R}/fig_decomposicao.png", dpi=110)
print("ok")
