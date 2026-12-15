"""Extrai SMILES válidos do subconjunto ChEMBL do MoleculeNet (chembl_sparse.csv.gz)
e grava uma amostra aleatória reprodutível em data/chembl_sample.smi."""
import csv, gzip, random, sys
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
smiles = []
with gzip.open(src, "rt") as fh:
    r = csv.reader(fh); next(r)
    for row in r:
        smiles.append(row[0])
random.Random(42).shuffle(smiles)
out = []
for s in smiles:
    m = Chem.MolFromSmiles(s)
    if m is None or m.GetNumAtoms() < 2:
        continue
    out.append(Chem.MolToSmiles(m))
    if len(out) == n:
        break
with open(dst, "w") as fh:
    fh.write("\n".join(out) + "\n")
print(f"{len(smiles)} linhas no arquivo, {len(out)} moléculas gravadas em {dst}")
