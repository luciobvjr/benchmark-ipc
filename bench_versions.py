"""Microbenchmark de (de)serialização entre versões do RDKit (cf. issue #9912).
Uso: PYTHONPATH=<dir da versão> python bench_versions.py SMILES_FILE OUT.jsonl"""
import json, pickle, sys, time
from rdkit import Chem, RDLogger, rdBase
RDLogger.DisableLog("rdApp.*")
smi = [l.strip() for l in open(sys.argv[1]) if l.strip()][:10000]
mols = [Chem.MolFromSmiles(s) for s in smi]
pk = [pickle.dumps(m) for m in mols]
bins = [m.ToBinary() for m in mols]
def t(f, xs):
    best = 1e9
    for _ in range(5):
        a = time.perf_counter(); [f(x) for x in xs]; best = min(best, time.perf_counter() - a)
    return best / len(xs) * 1e6
r = {"rdkit": rdBase.rdkitVersion,
     "pickle_dumps_us": t(pickle.dumps, mols), "pickle_loads_us": t(pickle.loads, pk),
     "tobinary_us": t(lambda m: m.ToBinary(), mols), "mol_from_bytes_us": t(Chem.Mol, bins),
     "smiles_parse_us": t(Chem.MolFromSmiles, smi),
     "bytes_per_mol": sum(map(len, bins)) / len(bins)}
print(json.dumps(r)); open(sys.argv[2], "a").write(json.dumps(r) + "\n")
