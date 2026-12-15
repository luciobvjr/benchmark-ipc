"""Funções compartilhadas: cargas de trabalho, transportes e amostrador de memória."""
import os, threading, time
import psutil
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator, rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------- dados
def load_smiles(path, n):
    with open(path) as fh:
        return [l.strip() for l in fh if l.strip()][:n]

# ---------------------------------------------------------------- cargas
_MFPGEN = None
def _mfpgen():
    global _MFPGEN
    if _MFPGEN is None:
        _MFPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return _MFPGEN

def wl_morgan(m):
    """Leve: fingerprint Morgan r=2, 2048 bits. Devolve nº de bits ligados."""
    return _mfpgen().GetFingerprint(m).GetNumOnBits()

_DESC = [Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA,
         Descriptors.NumHDonors, Descriptors.NumHAcceptors, Descriptors.NumRotatableBonds,
         Descriptors.RingCount, Descriptors.FractionCSP3, Descriptors.qed,
         rdMolDescriptors.CalcLabuteASA, Descriptors.BertzCT, Descriptors.BalabanJ]
def wl_desc(m):
    """Média: 12 descritores físico-químicos (inclui QED e BertzCT)."""
    return tuple(f(m) for f in _DESC)

def wl_embed(m):
    """Pesada: geração de 1 conformação 3D (ETKDGv3) com hidrogênios."""
    mh = Chem.AddHs(m)
    p = AllChem.ETKDGv3(); p.randomSeed = 42; p.maxIterations = 200
    return AllChem.EmbedMolecule(mh, p)

WORKLOADS = {"morgan": wl_morgan, "desc": wl_desc, "embed": wl_embed}

# ---------------------------------------------------------------- transportes
# Como a molécula chega ao worker. "prepare" roda no processo pai, fora do tempo
# (representa o formato em que os dados já estão); "decode" roda no worker.
#   mol    : objeto Mol enviado direto; o pickle (MolPickler) ocorre no envio.
#   smiles : string SMILES; o worker faz o parse (MolFromSmiles).
#   bytes  : bytes do MolPickler pré-computados (mol.ToBinary()); worker faz Chem.Mol(b).
#   cow    : nada é enviado além de índices; workers herdam a lista de Mol via fork
#            (copy-on-write). Limite inferior "sem serialização".
def prepare(transport, smiles):
    if transport == "smiles":
        return list(smiles)
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if transport == "bytes":
        return [m.ToBinary() for m in mols]
    return mols  # mol, cow

def decode(transport, x):
    if transport == "smiles":
        return Chem.MolFromSmiles(x)
    if transport == "bytes":
        return Chem.Mol(x)
    return x

# ---------------------------------------------------------------- memória
class MemSampler:
    """Amostra USS/RSS dos processos filhos (recursivo) a cada `dt` s."""
    def __init__(self, root_pid=None, dt=0.25, match=None):
        self.root = psutil.Process(root_pid or os.getpid()); self.dt = dt
        self.match = match  # se dado, só conta processos cujo cmdline contém este texto
        self.peak_total_uss = 0; self.peak_worker_uss = 0; self.peak_worker_rss = 0
        self._stop = threading.Event(); self._t = threading.Thread(target=self._run, daemon=True)
    def _run(self):
        while not self._stop.is_set():
            tot = 0
            for c in self.root.children(recursive=True):
                try:
                    if self.match and self.match not in " ".join(c.cmdline()):
                        continue
                    mi = c.memory_full_info()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
                tot += mi.uss
                self.peak_worker_uss = max(self.peak_worker_uss, mi.uss)
                self.peak_worker_rss = max(self.peak_worker_rss, mi.rss)
            self.peak_total_uss = max(self.peak_total_uss, tot)
            time.sleep(self.dt)
    def __enter__(self):
        self._t.start(); return self
    def __exit__(self, *a):
        self._stop.set(); self._t.join()
    def as_dict(self):
        mb = 1 / 2**20
        return {"peak_worker_uss_mb": self.peak_worker_uss * mb,
                "peak_worker_rss_mb": self.peak_worker_rss * mb,
                "peak_children_uss_mb": self.peak_total_uss * mb}

def env_info():
    import platform, sys, rdkit
    info = {"python": sys.version.split()[0], "rdkit": rdkit.__version__,
            "cpu": platform.processor() or "", "nproc": os.cpu_count(),
            "mem_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "platform": platform.platform()}
    try:
        with open("/proc/cpuinfo") as fh:
            info["cpu"] = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
    except Exception:
        pass
    for mod in ("dask", "distributed", "ray", "numpy"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    return info

# ---------------------------------------------------------------- retomada
def done_keys(path):
    """Chaves das execuções já gravadas, para retomar um benchmark interrompido."""
    import json
    keys = set()
    try:
        with open(path) as fh:
            for l in fh:
                d = json.loads(l)
                keys.add(run_key(d))
    except FileNotFoundError:
        pass
    return keys

def run_key(d):
    return (d.get("kind"), d.get("workload"), d.get("transport"), d.get("workers"),
            d.get("chunk"), d.get("rep"))
