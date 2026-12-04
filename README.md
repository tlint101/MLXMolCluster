[![MLX-Mol-Cluster](https://img.shields.io/pypi/v/mlx-mol-cluster.svg?label=MLX-Mol-Cluster&logo=pypi&logoColor=white)](https://pypi.org/project/mlx-mol-cluster/)
[![Python Versions](https://img.shields.io/badge/python-3.11+-blue.svg?logo=python&logoColor=white)](https://pypi.org/project/mlx-mol-cluster/)
[![MLX](https://img.shields.io/badge/MLX-0.31.0+-black?logo=apple&labelColor=gray)](https://github.com/ml-explore/mlx)

# MLXMolCluster

Leverage Apple Silicon GPUs with MLX for molecular clustering and 3D conformer generation.

## Features
- **Molecular Clustering**
  - `butina` — GPU-tiled sparse Taylor–Butina clustering with exact RDKit parity
  - `KMeans` — GPU k-means++ and Lloyd clustering
  - `HDBSCAN` — GPU distance/core-distance calculation with hierarchical density clustering
- **3D Conformer Generation**
  - `ConfGenerator` — GPU-accelerated ETKDGv3-style distance geometry and MMFF94/UFF force-field relaxation returning native RDKit `Chem.Mol` objects
  - `get_rmsd_matrix` — GPU batched heavy-atom Kabsch/QCP RMSD calculations
  - `cluster_conformers` — conformer deduplication and clustering via Butina or HDBSCAN
  - `to_sdf` — export conformer ensembles to `.sdf` or `.sdf.gz` with energy sorting, `top_n` filtering, and SDF metadata tags

Tutorial notebooks can be found [here](https://github.com/tlint101/MLXMolCluster/tree/main/tutorial).

## Installation
Install from PyPI:
```bash
uv add mlx-mol-cluster
# or
pip install mlx-mol-cluster
```
Or install directly from the GitHub repository:
```bash
uv add git+https://github.com/tlint101/MLXMolCluster.git
# or
pip install git+https://github.com/tlint101/MLXMolCluster.git
```

## Examples

### Molecular Clustering (Butina)
The following is an example of clustering molecules using Butina on MLX:
```python
from mlx_cluster import FPGenerator, fp_to_mlx, butina

# generate molecular fingerprints (multi-threaded on CPU)
fp_gen = FPGenerator(smi_list)
rdkit_fps = fp_gen.fingerprint(type='rdkit', nbits=1024, n_cpu=10)

# convert to MLX arrays
mlx_fp = fp_to_mlx(rdkit_fps)

# Butina cluster on GPU
butina_mlx = butina(mlx_fp)
```

A speed comparison can be seen in the [tutorial section](https://github.com/tlint101/MLXMolCluster/tree/main/tutorial). The clustering runs below were performed on an M2 Pro chip (10 CPU, 16 GPU):

![Comparisons of Clustering Methods](https://raw.githubusercontent.com/tlint101/MLXMolCluster/main/img/cluster_compare.png "Clustering 10,000 Molecules")

**NOTE:** The figure can be misleading. The figure shows the clustering speed of already generated molecular fingerprints. The main bottleneck of clustering remains on the generation of molecular fingerprints. This is done on the CPU before being converted to the GPU. Depending on the number of molecules, this can be time intensive.

### 3D Conformer Generation
Generating 3D conformations of molecules from SMILES strings is available using MLXMolCluster. 

`ConfGenerator.generate()` returns an RDKit `Chem.Mol` (or `list[Chem.Mol]` for a sequence of inputs) populated with 3D `Chem.Conformer`s, while storing generated coordinates, energies, heavy-atom indices, and optional clusters on the generator (`coords_`, `energies_`, `heavy_atom_indices_`, `clusters_`):
```python
from mlx_cluster import ConfGenerator, to_sdf

smi = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"  # ibuprofen

# generate and MMFF94-relax 64 conformers on Apple Silicon GPU
gen = ConfGenerator(
    num_confs=64,
    force_field="mmff94",
    prune_rms_thresh=0.5,
    random_state=42,
)
mol = gen.generate(smi)

print(f"Kept {mol.GetNumConformers()} conformers; min energy = {gen.energies_.min():.2f} kcal/mol")

# export the top 10 lowest-energy conformers to SDF (also supports .sdf.gz)
to_sdf(mol, "conformers.sdf", sort_by_energy=True, top_n=10)
```

#### CPU vs. GPU Conformer Generation Performance (Apple M4, 10 CPU)
 Speed comparison can be seen in the [3D conformers tutorial](https://github.com/tlint101/MLXMolCluster/blob/main/tutorial/03-conformers.ipynb)):

![3D Conformation Generation Time](https://raw.githubusercontent.com/tlint101/MLXMolCluster/main/img/conformer_compare.png "3D Conformation Generation Time — Single Molecule (K = 4 to 512) & Multi-Molecule Batch (M = 1 to 64, 32 confs/mol): RDKit CPU vs. RDKit CPU (Multithread) vs. MLX (Apple Silicon M4)")

**NOTE:** GPU conformer generation is most effective for medium-to-large ensembles (roughly `K >= 20–32` per molecule or batched multi-molecule runs). For very small conformer counts (e.g. `K = 4`), fixed Metal dispatch and first-call compilation overhead make multithreaded RDKit on CPU faster (0.056 s vs. 0.146 s). Molecule parsing, bounds/torsion extraction, force-field typing, and stereochemistry auditing stay on CPU via RDKit, with automatic UFF fallback when MMFF94 parameters are unavailable (such as boron- or selenium-containing molecules).

### Additional
Collaborations are welcome!
