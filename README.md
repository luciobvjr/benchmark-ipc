# Benchmark de serialização IPC no RDKit (MO833)

Scripts e dados brutos do relatório "Benchmark ampliado de serialização IPC no RDKit".

## Reprodução

```sh
python -m venv venv && . venv/bin/activate
pip install rdkit==2026.9.3 "dask[distributed]" ray psutil matplotlib pandas
curl -O https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/chembl_sparse.csv.gz
python prep_data.py chembl_sparse.csv.gz chembl_sample.smi 60000
python bench_mp.py chembl_sample.smi results/mp.jsonl            # morgan desc embed
python bench_breakdown.py chembl_sample.smi results/breakdown.jsonl
python bench_frameworks.py chembl_sample.smi results/frameworks.jsonl dask ray
python bench_versions.py chembl_sample.smi results/versions.jsonl  # repetir com PYTHONPATH de outras versões
python analyze.py results
```

Os scripts retomam de onde pararam: execuções já gravadas no `.jsonl` são puladas.
Rode um benchmark por vez, sem outra carga na máquina.

## Arquivos

- `common.py`: cargas (morgan, desc, embed), transportes (mol, smiles, bytes, cow), amostrador de memória.
- `bench_mp.py`: multiprocessing.Pool, serial e threads C++; varia workers, chunksize, carga, transporte.
- `bench_breakdown.py`: decomposição serializar / transferir / desserializar / decodificar / computar.
- `bench_frameworks.py`: Dask distributed e Ray.
- `bench_versions.py`: (de)serialização em várias versões do RDKit (issue #9912).
- `analyze.py`: medianas em `results/summary_*.csv` e figuras `results/fig_*.png`.
- `results/*.jsonl`: dados brutos, uma linha por execução (a primeira linha traz hardware e versões).
