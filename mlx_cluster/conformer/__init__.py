"""Apple Silicon GPU-accelerated 3D molecular conformer generation, relaxation, and RMSD clustering."""

from .dg import check_chiral_gpu, embed_dg_gpu, init_coords_4d
from .forcefield import (
    ff_energy,
    ff_energy_and_grad,
    mmff94_energy,
    mmff94_energy_and_grad,
    mmff94_energy_terms,
    optimize_ff_gpu,
    uff_energy,
    uff_energy_and_grad,
    uff_energy_terms,
)
from .generator import ConfGenerator, to_sdf
from .prep import (
    BUCKET_SIZES,
    BucketBatch,
    GPUFFBatch,
    MMFFParams,
    MolSystem,
    UFFParams,
    collate_bucket,
    group_into_buckets,
    prepare_molecule,
    prepare_molecules,
    select_bucket_size,
)
from .rmsd import cluster_conformers, get_rmsd_matrix

__all__ = [
    "BUCKET_SIZES",
    "BucketBatch",
    "ConfGenerator",
    "GPUFFBatch",
    "MMFFParams",
    "MolSystem",
    "UFFParams",
    "check_chiral_gpu",
    "cluster_conformers",
    "collate_bucket",
    "embed_dg_gpu",
    "ff_energy",
    "ff_energy_and_grad",
    "get_rmsd_matrix",
    "group_into_buckets",
    "init_coords_4d",
    "mmff94_energy",
    "mmff94_energy_and_grad",
    "mmff94_energy_terms",
    "optimize_ff_gpu",
    "prepare_molecule",
    "prepare_molecules",
    "select_bucket_size",
    "uff_energy",
    "uff_energy_and_grad",
    "uff_energy_terms",
    "to_sdf",
]
