"""High-level Apple Silicon GPU-accelerated 3D molecular conformer generator."""

from __future__ import annotations

import gzip
import math
import os
import time
from typing import Optional, Sequence, Union

import mlx.core as mx
import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

from .dg import check_chiral_gpu, embed_dg_gpu
from .forcefield import ff_energy, optimize_ff_gpu
from .prep import (
    MolSystem,
    collate_bucket,
    group_into_buckets,
    prepare_molecule,
    prepare_molecules,
)
from .rmsd import cluster_conformers

_VALID_FORCE_FIELDS = ("mmff94", "uff", "none")
_VALID_INIT_METHODS = ("metric", "random_coords")
_VALID_OPTIMIZERS = ("fire", "lbfgs", "hybrid")


def _check_stereo_on_mol(test_mol: Chem.Mol, pos_np: np.ndarray, sys: MolSystem) -> bool:
    """Verify exact tetrahedral chirality and E/Z double-bond stereo using a reusable RDKit Mol."""
    if not sys.expected_chiral_tags and not sys.expected_ez_bonds:
        return True

    conf = test_mol.GetConformer(0)
    n = sys.num_atoms
    for i in range(n):
        conf.SetAtomPosition(i, Point3D(float(pos_np[i, 0]), float(pos_np[i, 1]), float(pos_np[i, 2])))

    Chem.AssignStereochemistryFrom3D(test_mol, confId=0, replaceExistingTags=True)

    for atom_idx, expected_tag in sys.expected_chiral_tags.items():
        if test_mol.GetAtomWithIdx(atom_idx).GetChiralTag() != expected_tag:
            return False

    if sys.expected_ez_bonds:
        Chem.AssignStereochemistry(test_mol, cleanIt=True, force=True)
        for bond_idx, expected_ez in sys.expected_ez_bonds.items():
            actual_ez = test_mol.GetBondWithIdx(bond_idx).GetStereo()
            if expected_ez in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
                if actual_ez not in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
                    return False
            elif expected_ez in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
                if actual_ez not in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
                    return False

    return True


def _make_stereo_probe_mol(mol_template: Chem.Mol, num_atoms: int) -> Chem.Mol:
    """Create a lightweight reusable RDKit Mol with one conformer for stereochemistry auditing."""
    probe = Chem.Mol(mol_template)
    probe.RemoveAllConformers()
    probe.AddConformer(Chem.Conformer(num_atoms), assignId=True)
    return probe


def _write_conformers_to_mol(
    mol_template: Chem.Mol,
    coords_np: np.ndarray,
    energies_np: Optional[np.ndarray] = None,
    cluster_ids: Optional[Sequence[int]] = None,
) -> Chem.Mol:
    """Populate a fresh RDKit Mol copy with 3D Chem.Conformers and optional per-conformer props."""
    out_mol = Chem.Mol(mol_template)
    out_mol.RemoveAllConformers()
    k, n, _ = coords_np.shape
    coords64 = np.ascontiguousarray(coords_np, dtype=np.float64)
    for c_idx in range(k):
        conf = Chem.Conformer(n)
        pts = coords64[c_idx]
        for a_idx in range(n):
            conf.SetAtomPosition(a_idx, Point3D(float(pts[a_idx, 0]), float(pts[a_idx, 1]), float(pts[a_idx, 2])))
        if energies_np is not None:
            e_val = float(energies_np[c_idx])
            if math.isfinite(e_val):
                conf.SetDoubleProp("Energy", e_val)
        if cluster_ids is not None:
            conf.SetIntProp("Cluster_ID", int(cluster_ids[c_idx]))
        out_mol.AddConformer(conf, assignId=True)
    return out_mol


class ConfGenerator:
    """
    Apple Silicon GPU-accelerated 3D molecular conformer generator using MLX + RDKit.

    Mirrors RDKit's ETKDGv3 + MMFF94/UFF pipeline while vectorizing per-conformer
    distance-geometry embedding, torsion refinement, force-field relaxation, and
    Kabsch/QCP RMSD deduplication on the GPU.
    """

    def __init__(
        self,
        num_confs: int = 64,
        force_field: str = "mmff94",
        init_method: str = "metric",
        optimizer: str = "lbfgs",
        use_exp_torsions: bool = True,
        enforce_chirality: bool = True,
        oversample_factor: float = 1.25,
        dg_max_iter: int = 300,
        ff_max_iter: int = 200,
        prune_rms_thresh: Optional[float] = None,
        chunk_size: int = 1024,
        n_cpu: int = 4,
        random_state: Optional[int] = None,
    ):
        """
        Initialize the GPU conformer generator.

        :param num_confs: int
            Target number of 3D conformers per molecule. Defaults to 64.
        :param force_field: str
            Force field for relaxation: ``"mmff94"``, ``"uff"``, or ``"none"``.
            Automatically falls back to UFF for molecules lacking MMFF94 parameters.
        :param init_method: str
            4D coordinate initialization: ``"metric"`` (GPU block-4 power iteration)
            or ``"random_coords"`` (4D random box).
        :param optimizer: str
            Optimizer strategy: ``"lbfgs"``, ``"fire"``, or ``"hybrid"`` (FIRE for DG, L-BFGS for FF).
        :param use_exp_torsions: bool
            Whether to apply Stage 3 ETKDGv3 experimental torsion & planarity refinement.
        :param enforce_chirality: bool
            Whether to enforce tetrahedral chirality and E/Z double-bond stereochemistry.
        :param oversample_factor: float
            Multiplier (>= 1.0) on GPU-generated conformers to absorb chiral/stereo filtering.
        :param dg_max_iter: int
            Total distance-geometry optimizer iterations (Stages 1 + 2).
        :param ff_max_iter: int
            Maximum force-field relaxation iterations (Stage 4).
        :param prune_rms_thresh: Optional[float]
            Optional heavy-atom Kabsch RMSD threshold (Angstroms) for Butina deduplication.
        :param chunk_size: int
            Row chunk size for GPU QCP pairwise RMSD matrix computation.
        :param n_cpu: int
            CPU threads for RDKit preprocessing.
        :param random_state: Optional[int]
            Optional integer seed for reproducible GPU PRNG keys.
        """
        if num_confs < 1:
            raise ValueError(f"num_confs must be >= 1, got {num_confs}.")
        ff_l = force_field.lower()
        if ff_l not in _VALID_FORCE_FIELDS:
            raise ValueError(f"Unknown force_field '{force_field}'. Expected one of {_VALID_FORCE_FIELDS}.")
        init_l = init_method.lower()
        if init_l not in _VALID_INIT_METHODS:
            raise ValueError(f"Unknown init_method '{init_method}'. Expected one of {_VALID_INIT_METHODS}.")
        opt_l = optimizer.lower()
        if opt_l not in _VALID_OPTIMIZERS:
            raise ValueError(f"Unknown optimizer '{optimizer}'. Expected one of {_VALID_OPTIMIZERS}.")
        if oversample_factor < 1.0:
            raise ValueError(f"oversample_factor must be >= 1.0, got {oversample_factor}.")
        if dg_max_iter < 0:
            raise ValueError(f"dg_max_iter must be >= 0, got {dg_max_iter}.")
        if ff_max_iter < 0:
            raise ValueError(f"ff_max_iter must be >= 0, got {ff_max_iter}.")
        if prune_rms_thresh is not None and prune_rms_thresh <= 0.0:
            raise ValueError(f"prune_rms_thresh must be > 0, got {prune_rms_thresh}.")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        if n_cpu < 1:
            raise ValueError(f"n_cpu must be >= 1, got {n_cpu}.")

        self.num_confs = int(num_confs)
        self.force_field = ff_l
        self.init_method = init_l
        self.optimizer = opt_l
        self.use_exp_torsions = bool(use_exp_torsions)
        self.enforce_chirality = bool(enforce_chirality)
        self.oversample_factor = float(oversample_factor)
        self.dg_max_iter = int(dg_max_iter)
        self.ff_max_iter = int(ff_max_iter)
        self.prune_rms_thresh = float(prune_rms_thresh) if prune_rms_thresh is not None else None
        self.chunk_size = int(chunk_size)
        self.n_cpu = int(n_cpu)
        self.random_state = random_state

        self._key = None if random_state is None else mx.random.key(int(random_state))
        self.coords_: Optional[Union[mx.array, list[mx.array]]] = None
        self.energies_: Optional[Union[np.ndarray, list[np.ndarray]]] = None
        self.heavy_atom_indices_: Optional[Union[np.ndarray, list[np.ndarray]]] = None
        self.clusters_: Optional[Union[list, list[list]]] = None
        self.last_timings_: dict[str, float] = {}

    def _split_key(self) -> Optional[mx.array]:
        if self._key is None:
            return None
        self._key, subkey = mx.random.split(self._key)
        return subkey

    def _normalize_mol_input(
        self,
        mols: Union[str, Chem.Mol, Sequence[Union[str, Chem.Mol]]],
    ) -> tuple[list[Union[str, Chem.Mol]], bool]:
        if isinstance(mols, (str, Chem.Mol)):
            return [mols], True
        mol_list = list(mols)
        if not mol_list:
            raise ValueError("mols sequence must not be empty.")
        return mol_list, False

    def embed(
        self,
        mols: Union[str, Chem.Mol, Sequence[Union[str, Chem.Mol]]],
    ) -> list[mx.array]:
        """
        Run CPU bounds/ETKDG extraction + GPU 4D->3D embedding & ETKDG refinement only.

        :param mols: Union[str, Chem.Mol, Sequence[Union[str, Chem.Mol]]]
            Single SMILES/Mol or sequence of SMILES/Mols.
        :return: list[mx.array]
            List of 3D coordinate arrays, one per molecule, each of shape ``(num_confs, N_i, 3)``.
        """
        mol_list, _ = self._normalize_mol_input(mols)
        systems = prepare_molecules(
            mol_list,
            force_field="none",
            use_exp_torsions=self.use_exp_torsions,
            enforce_chirality=self.enforce_chirality,
            n_cpu=self.n_cpu,
        )
        buckets = group_into_buckets(systems, by_force_field=False)
        outputs: list[Optional[mx.array]] = [None] * len(systems)

        etk_iters = 80 if self.use_exp_torsions else 0
        etk_opt = "fire" if self.optimizer == "fire" else "lbfgs"

        for orig_indices, batch in buckets:
            method = self.init_method
            if method == "metric" and any(s.has_macrocycle for s in batch.systems):
                method = "random_coords"
            coords_4d = embed_dg_gpu(
                batch,
                num_confs=self.num_confs,
                init_method=method,
                use_exp_torsions=self.use_exp_torsions,
                dg_max_iter=self.dg_max_iter,
                etk_max_iter=etk_iters,
                optimizer=etk_opt,
                key=self._split_key(),
            )
            mx.eval(coords_4d)
            for local_i, global_i in enumerate(orig_indices):
                n_atoms = systems[global_i].num_atoms
                outputs[global_i] = coords_4d[local_i, :, :n_atoms, :]

        return [c for c in outputs if c is not None]

    def optimize(
        self,
        mol: Union[str, Chem.Mol],
        coords: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """
        Optimize an existing batch of 3D coordinates ``(K, N, 3)`` using GPU MMFF94/UFF.

        :param mol: Union[str, Chem.Mol]
            Target molecule (SMILES or RDKit Mol).
        :param coords: mx.array
            Initial 3D coordinates of shape ``(K, N, 3)`` (float32).
        :return: tuple[mx.array, mx.array]
            ``(optimized_coords (K, N, 3), energies (K,))`` on GPU.
        """
        coords_arr = mx.array(coords, dtype=mx.float32) if not isinstance(coords, mx.array) else coords.astype(mx.float32)
        if coords_arr.ndim != 3 or coords_arr.shape[-1] != 3:
            raise ValueError(f"Expected coords of shape (K, N, 3), got {coords_arr.shape}.")

        add_hs = True
        if isinstance(mol, Chem.Mol) and mol.GetNumAtoms() == coords_arr.shape[1]:
            add_hs = False

        sys = prepare_molecule(
            mol,
            force_field=self.force_field,
            use_exp_torsions=False,
            enforce_chirality=False,
            add_hs=add_hs,
        )
        if sys.num_atoms != coords_arr.shape[1]:
            raise ValueError(
                f"Coordinate atom count ({coords_arr.shape[1]}) does not match molecule atom count ({sys.num_atoms})."
            )
        opt_coords, energies = optimize_ff_gpu(
            coords_arr,
            sys,
            max_iter=self.ff_max_iter,
            optimizer=self.optimizer,
        )
        mx.eval(opt_coords, energies)
        return opt_coords, energies

    def _run_bucket_pipeline(
        self,
        batch,
        k_gen: int,
    ) -> tuple[mx.array, mx.array, mx.array, float, float]:
        """Run GPU DG/ETKDG + GPU FF + GPU chiral filter on one BucketBatch."""
        method = self.init_method
        if method == "metric" and any(s.has_macrocycle for s in batch.systems):
            method = "random_coords"

        has_ff = batch.ff_batch is not None and batch.ff_batch.ff_type != "none" and self.ff_max_iter > 0
        if self.use_exp_torsions:
            etk_iters = 50 if has_ff else 80
            etk_opt = "fire" if (has_ff or self.optimizer == "fire") else "lbfgs"
        else:
            etk_iters = 0
            etk_opt = "fire"

        t_dg0 = time.perf_counter()
        coords = embed_dg_gpu(
            batch,
            num_confs=k_gen,
            init_method=method,
            use_exp_torsions=self.use_exp_torsions,
            dg_max_iter=self.dg_max_iter,
            etk_max_iter=etk_iters,
            optimizer=etk_opt,
            key=self._split_key(),
        )
        mx.eval(coords)
        t_dg = time.perf_counter() - t_dg0

        t_ff0 = time.perf_counter()
        if batch.ff_batch is not None and batch.ff_batch.ff_type != "none" and self.ff_max_iter > 0:
            coords, energies = optimize_ff_gpu(
                coords,
                batch.ff_batch,
                num_atoms=batch.num_atoms,
                max_iter=self.ff_max_iter,
                optimizer=self.optimizer,
            )
        else:
            energies = (
                ff_energy(coords, batch.ff_batch)
                if batch.ff_batch is not None
                else mx.zeros(coords.shape[:2], dtype=mx.float32)
            )
        chiral_ok = (
            check_chiral_gpu(coords, batch)
            if self.enforce_chirality
            else mx.ones(coords.shape[:2], dtype=mx.bool_)
        )
        mx.eval(coords, energies, chiral_ok)
        t_ff = time.perf_counter() - t_ff0
        return coords, energies, chiral_ok, t_dg, t_ff

    def _finalize_molecule(
        self,
        sys: MolSystem,
        coords_np: np.ndarray,
        energies_np: np.ndarray,
        gpu_chiral_ok: np.ndarray,
    ) -> tuple[tuple[Chem.Mol, mx.array, np.ndarray, np.ndarray, Optional[list]], float, float, float]:
        """Filter by stereo/finiteness, sort by energy, optionally prune by GPU RMSD, and export RDKit Mol."""
        finite_ok = np.isfinite(energies_np) & np.all(np.isfinite(coords_np), axis=(1, 2))
        candidates = np.where(finite_ok & gpu_chiral_ok)[0]
        candidates = candidates[np.argsort(energies_np[candidates])]

        kept_indices: list[int] = []
        need_stereo_audit = self.enforce_chirality and (
            bool(sys.expected_chiral_tags) or bool(sys.expected_ez_bonds)
        )
        probe_mol = _make_stereo_probe_mol(sys.mol, sys.num_atoms) if need_stereo_audit else None
        for idx in candidates:
            if not need_stereo_audit or _check_stereo_on_mol(probe_mol, coords_np[idx], sys):
                kept_indices.append(int(idx))
                if len(kept_indices) >= self.num_confs and self.prune_rms_thresh is None:
                    break

        t_retry_dg = 0.0
        t_retry_ff = 0.0
        # If fewer than num_confs survived (rare, e.g. highly strained polycyclic stereocenters),
        # run one retry batch on GPU
        if len(kept_indices) < self.num_confs and need_stereo_audit:
            retry_k = max(self.num_confs, int(math.ceil((self.num_confs - len(kept_indices)) * 2.0)))
            retry_batch = collate_bucket([sys], bucket_size=None, include_ff=True)
            r_coords, r_energies, r_ok, t_retry_dg, t_retry_ff = self._run_bucket_pipeline(
                retry_batch, k_gen=retry_k
            )
            r_coords_np = np.array(np.asarray(memoryview(r_coords[0])), copy=True)[:, : sys.num_atoms, :]
            r_energies_np = np.array(np.asarray(memoryview(r_energies[0])), copy=True).astype(np.float64)
            r_ok_np = np.asarray(memoryview(r_ok[0])).astype(bool)

            r_finite = np.isfinite(r_energies_np) & np.all(np.isfinite(r_coords_np), axis=(1, 2))
            r_cands = np.where(r_finite & r_ok_np)[0]
            r_cands = r_cands[np.argsort(r_energies_np[r_cands])]

            extra_coords = []
            extra_energies = []
            for idx in r_cands:
                if _check_stereo_on_mol(probe_mol, r_coords_np[idx], sys):
                    extra_coords.append(r_coords_np[idx])
                    extra_energies.append(r_energies_np[idx])
                    if len(kept_indices) + len(extra_coords) >= self.num_confs:
                        break
            if extra_coords:
                base_c = coords_np[kept_indices] if kept_indices else np.zeros((0, sys.num_atoms, 3), dtype=np.float32)
                base_e = energies_np[kept_indices] if kept_indices else np.zeros((0,), dtype=np.float64)
                sel_coords_np = np.concatenate([base_c, np.stack(extra_coords, axis=0)], axis=0)
                sel_energies_np = np.concatenate([base_e, np.asarray(extra_energies, dtype=np.float64)], axis=0)
                order = np.argsort(sel_energies_np)
                sel_coords_np = sel_coords_np[order]
                sel_energies_np = sel_energies_np[order]
            else:
                sel_coords_np = coords_np[kept_indices]
                sel_energies_np = energies_np[kept_indices]
        else:
            sel_coords_np = coords_np[kept_indices]
            sel_energies_np = energies_np[kept_indices]

        if self.prune_rms_thresh is None and len(sel_energies_np) > self.num_confs:
            sel_coords_np = sel_coords_np[: self.num_confs]
            sel_energies_np = sel_energies_np[: self.num_confs]

        clusters: Optional[list] = None
        cluster_ids: Optional[list[int]] = None
        t_rmsd = 0.0
        if self.prune_rms_thresh is not None and len(sel_energies_np) >= 2:
            t_r0 = time.perf_counter()
            coords_mx = mx.array(sel_coords_np, dtype=mx.float32)
            clusters = cluster_conformers(
                coords_mx,
                cutoff=self.prune_rms_thresh,
                method="butina",
                atom_indices=sys.heavy_atom_indices,
                chunk_size=self.chunk_size,
            )
            t_rmsd = time.perf_counter() - t_r0
            # Keep the lowest-energy representative from each cluster, tracking cluster index 0..C-1
            rep_pairs = [
                (min(cluster, key=lambda idx: float(sel_energies_np[idx])), cid)
                for cid, cluster in enumerate(clusters)
            ]
            rep_pairs.sort(key=lambda pair: (float(sel_energies_np[pair[0]]), pair[0]))
            if len(rep_pairs) > self.num_confs:
                rep_pairs = rep_pairs[: self.num_confs]
            rep_indices = [pair[0] for pair in rep_pairs]
            cluster_ids = [pair[1] for pair in rep_pairs]
            sel_coords_np = sel_coords_np[rep_indices]
            sel_energies_np = sel_energies_np[rep_indices]
        elif self.prune_rms_thresh is not None and len(sel_energies_np) == 1:
            clusters = [(0,)]
            cluster_ids = [0]
        elif self.prune_rms_thresh is not None:
            clusters = []
            cluster_ids = []

        coords_gpu = mx.array(sel_coords_np, dtype=mx.float32)
        mx.eval(coords_gpu)
        energies_f64 = np.asarray(sel_energies_np, dtype=np.float64)
        out_mol = _write_conformers_to_mol(
            sys.mol,
            sel_coords_np,
            energies_np=energies_f64,
            cluster_ids=cluster_ids,
        )

        return (
            (out_mol, coords_gpu, energies_f64, sys.heavy_atom_indices.copy(), clusters),
            t_rmsd,
            t_retry_dg,
            t_retry_ff,
        )

    def generate(
        self,
        mols: Union[str, Chem.Mol, Sequence[Union[str, Chem.Mol]]],
    ) -> Union[Chem.Mol, list[Chem.Mol]]:
        """
        Run end-to-end CPU prep -> GPU DG/ETKDG -> GPU FF -> stereochemistry audit ->
        optional GPU QCP RMSD pruning -> RDKit Mol export.

        Each returned conformer carries ``Energy`` (double prop, when finite) and,
        when ``prune_rms_thresh`` is set, ``Cluster_ID`` (int prop, ``0..C-1``).
        Fitted array attributes (``coords_``, ``energies_``, ``heavy_atom_indices_``,
        ``clusters_``, and ``last_timings_``) are populated on ``self``.

        :param mols: Union[str, Chem.Mol, Sequence[Union[str, Chem.Mol]]]
            Single SMILES/Mol (returns a ``Chem.Mol``) or sequence (returns ``list[Chem.Mol]``).
        :return: Union[Chem.Mol, list[Chem.Mol]]
            RDKit molecule(s) populated with surviving 3D conformers.
        """
        mol_list, is_single = self._normalize_mol_input(mols)

        t0 = time.perf_counter()
        systems = prepare_molecules(
            mol_list,
            force_field=self.force_field,
            use_exp_torsions=self.use_exp_torsions,
            enforce_chirality=self.enforce_chirality,
            n_cpu=self.n_cpu,
        )
        buckets = group_into_buckets(systems, by_force_field=True)
        t_prep = time.perf_counter() - t0

        out_mols: list[Optional[Chem.Mol]] = [None] * len(systems)
        out_coords: list[Optional[mx.array]] = [None] * len(systems)
        out_energies: list[Optional[np.ndarray]] = [None] * len(systems)
        out_heavy_idx: list[Optional[np.ndarray]] = [None] * len(systems)
        out_clusters: list[Optional[list]] = [None] * len(systems)

        total_dg = 0.0
        total_ff = 0.0
        total_rmsd = 0.0
        total_post = 0.0

        for orig_indices, batch in buckets:
            has_stereo = self.enforce_chirality and (batch.has_chiral or batch.has_ez)
            need_oversample = has_stereo or (self.prune_rms_thresh is not None)
            k_gen = int(math.ceil(self.num_confs * self.oversample_factor)) if need_oversample else self.num_confs

            coords, energies, chiral_ok, t_dg, t_ff = self._run_bucket_pipeline(batch, k_gen=k_gen)
            total_dg += t_dg
            total_ff += t_ff

            t_post0 = time.perf_counter()
            # Zero-copy unified-memory views (kept alive while extracting per-molecule slices)
            coords_view = np.asarray(memoryview(coords))
            energies_view = np.asarray(memoryview(energies))
            chiral_view = np.asarray(memoryview(chiral_ok))

            bucket_rmsd = 0.0
            bucket_retry_gpu = 0.0
            for local_i, global_i in enumerate(orig_indices):
                sys = systems[global_i]
                n_atoms = sys.num_atoms
                c_np = np.array(coords_view[local_i, :, :n_atoms, :], dtype=np.float32, copy=True)
                e_np = np.array(energies_view[local_i], dtype=np.float64, copy=True)
                ok_np = np.array(chiral_view[local_i], dtype=bool, copy=True)

                (mol_out, coords_gpu, e_f64, heavy_idx, cl), t_r, t_rdg, t_rff = self._finalize_molecule(
                    sys, c_np, e_np, ok_np
                )
                total_rmsd += t_r
                bucket_rmsd += t_r
                total_dg += t_rdg
                total_ff += t_rff
                bucket_retry_gpu += t_rdg + t_rff
                out_mols[global_i] = mol_out
                out_coords[global_i] = coords_gpu
                out_energies[global_i] = e_f64
                out_heavy_idx[global_i] = heavy_idx
                out_clusters[global_i] = cl
            total_post += max(0.0, (time.perf_counter() - t_post0) - bucket_rmsd - bucket_retry_gpu)

        final_mols = [m for m in out_mols if m is not None]
        final_coords = [c for c in out_coords if c is not None]
        final_energies = [e for e in out_energies if e is not None]
        final_heavy = [h for h in out_heavy_idx if h is not None]

        if is_single:
            self.coords_ = final_coords[0]
            self.energies_ = final_energies[0]
            self.heavy_atom_indices_ = final_heavy[0]
            self.clusters_ = out_clusters[0] if self.prune_rms_thresh is not None else None
        else:
            self.coords_ = final_coords
            self.energies_ = final_energies
            self.heavy_atom_indices_ = final_heavy
            self.clusters_ = (
                [c if c is not None else [] for c in out_clusters]
                if self.prune_rms_thresh is not None
                else None
            )

        self.last_timings_ = {
            "cpu_prep_s": t_prep,
            "gpu_dg_s": total_dg,
            "gpu_ff_s": total_ff,
            "gpu_rmsd_s": total_rmsd,
            "cpu_post_s": max(0.0, total_post),
        }

        return final_mols[0] if is_single else final_mols


def _read_conf_energy(conf: Chem.Conformer) -> Optional[float]:
    if not conf.HasProp("Energy"):
        return None
    try:
        return float(conf.GetDoubleProp("Energy"))
    except (ValueError, KeyError, RuntimeError):
        try:
            return float(conf.GetProp("Energy"))
        except (ValueError, KeyError):
            return None


def _read_conf_cluster_id(conf: Chem.Conformer) -> Optional[int]:
    if not conf.HasProp("Cluster_ID"):
        return None
    try:
        return int(conf.GetIntProp("Cluster_ID"))
    except (ValueError, KeyError, RuntimeError):
        try:
            return int(conf.GetProp("Cluster_ID"))
        except (ValueError, KeyError):
            return None


def to_sdf(
    mols: Union[Chem.Mol, Sequence[Chem.Mol]],
    path: Union[str, os.PathLike],
    *,
    energies: Optional[Union[Sequence[float], Sequence[Sequence[float]]]] = None,
    sort_by_energy: bool = False,
    top_n: Optional[int] = None,
    remove_hs: bool = False,
    include_props: bool = True,
) -> int:
    """
    Write conformers from one or more RDKit ``Chem.Mol`` objects to an ``.sdf`` or ``.sdf.gz`` file.

    Reads per-conformer ``Energy`` and ``Cluster_ID`` properties when present (with optional
    explicit ``energies`` override), supports plain RDKit conformers without MLX properties,
    and writes SDF data tags (``Conformer_ID``, ``Energy_kcal_mol``, ``Cluster_ID``) on a
    temporary copy without mutating the caller's ``Chem.Mol`` objects.

    :param mols: Union[Chem.Mol, Sequence[Chem.Mol]]
        Single RDKit molecule or sequence of RDKit molecules with 3D conformers.
    :param path: Union[str, os.PathLike]
        Output path ending in ``.sdf`` or ``.sdf.gz``.
    :param energies: Optional[Union[Sequence[float], Sequence[Sequence[float]]]]
        Optional explicit per-conformer energies overriding ``Energy`` conformer properties.
        Pass a 1D sequence for a single ``Chem.Mol`` or a sequence of 1D sequences for multiple molecules.
    :param sort_by_energy: bool
        If ``True``, sort conformers ascending by energy per molecule before slicing/writing.
    :param top_n: Optional[int]
        Maximum number of conformers to write per molecule (must be ``>= 1`` if provided).
    :param remove_hs: bool
        If ``True``, strip explicit hydrogens from each molecule before writing.
    :param include_props: bool
        If ``True``, write ``Conformer_ID`` (and ``Energy_kcal_mol`` / ``Cluster_ID`` when available)
        as SDF properties.
    :return: int
        Total number of conformer records written to disk.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a str or os.PathLike, got {type(path).__name__}.")
    path_str = os.fspath(path)
    if not isinstance(path_str, str) or not path_str.strip():
        raise ValueError("path must be a non-empty file path string.")

    if top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or int(top_n) < 1:
            raise ValueError(f"top_n must be an integer >= 1, got {top_n!r}.")
        top_n_int: Optional[int] = int(top_n)
    else:
        top_n_int = None

    if isinstance(mols, Chem.Mol):
        mol_list = [mols]
        is_single = True
    elif isinstance(mols, (str, bytes)) or not isinstance(mols, Sequence):
        raise TypeError(f"mols must be a Chem.Mol or Sequence[Chem.Mol], got {type(mols).__name__}.")
    else:
        mol_list = list(mols)
        is_single = False
        if not mol_list:
            raise ValueError("mols sequence must not be empty.")
        for idx, m in enumerate(mol_list):
            if not isinstance(m, Chem.Mol):
                raise TypeError(f"mols[{idx}] must be a Chem.Mol, got {type(m).__name__}.")

    energies_per_mol: list[Optional[list[float]]] = [None] * len(mol_list)
    if energies is not None:
        if is_single:
            if isinstance(energies, np.ndarray) and energies.ndim == 2 and energies.shape[0] == 1:
                e_seq = energies[0].tolist()
            elif (
                isinstance(energies, Sequence)
                and not isinstance(energies, (str, bytes))
                and len(energies) == 1
                and isinstance(energies[0], (Sequence, np.ndarray))
                and not isinstance(energies[0], (str, bytes))
            ):
                e_seq = list(energies[0])
            elif isinstance(energies, (Sequence, np.ndarray)) and not isinstance(energies, (str, bytes)):
                e_seq = list(energies)
            else:
                raise TypeError("energies for a single Chem.Mol must be a 1D sequence of floats.")
            if len(e_seq) != mol_list[0].GetNumConformers():
                raise ValueError(
                    f"energies length ({len(e_seq)}) does not match conformer count ({mol_list[0].GetNumConformers()})."
                )
            energies_per_mol[0] = [float(v) for v in e_seq]
        else:
            if not isinstance(energies, (Sequence, np.ndarray)) or isinstance(energies, (str, bytes)):
                raise TypeError("energies for a sequence of molecules must be a sequence of per-molecule energy sequences.")
            e_outer = list(energies)
            if len(e_outer) != len(mol_list):
                raise ValueError(
                    f"energies outer length ({len(e_outer)}) does not match number of molecules ({len(mol_list)})."
                )
            for idx, (m, e_item) in enumerate(zip(mol_list, e_outer)):
                if e_item is None:
                    energies_per_mol[idx] = None
                    continue
                e_seq = list(e_item)
                if len(e_seq) != m.GetNumConformers():
                    raise ValueError(
                        f"energies[{idx}] length ({len(e_seq)}) does not match mols[{idx}] conformer count ({m.GetNumConformers()})."
                    )
                energies_per_mol[idx] = [float(v) for v in e_seq]

    def _emit_all(writer: Chem.SDWriter) -> int:
        written = 0
        for mol, e_override in zip(mol_list, energies_per_mol):
            confs = list(mol.GetConformers())
            if not confs:
                continue

            records: list[tuple[int, Optional[float], Optional[int]]] = []
            for k_idx, conf in enumerate(confs):
                cid = int(conf.GetId())
                e_val = e_override[k_idx] if e_override is not None else _read_conf_energy(conf)
                cl_val = _read_conf_cluster_id(conf)
                records.append((cid, e_val, cl_val))

            if sort_by_energy:
                records.sort(
                    key=lambda rec: (
                        (0, rec[1])
                        if (rec[1] is not None and math.isfinite(rec[1]))
                        else (1, float("inf"))
                    )
                )

            if top_n_int is not None:
                records = records[:top_n_int]

            work_mol = Chem.Mol(mol)
            if remove_hs:
                work_mol = Chem.RemoveHs(work_mol)

            for cid, e_val, cl_val in records:
                if include_props:
                    work_mol.SetProp("Conformer_ID", str(cid))
                    if e_val is not None and math.isfinite(e_val):
                        work_mol.SetProp("Energy_kcal_mol", f"{e_val:.6f}")
                    elif work_mol.HasProp("Energy_kcal_mol"):
                        work_mol.ClearProp("Energy_kcal_mol")
                    if cl_val is not None:
                        work_mol.SetProp("Cluster_ID", str(cl_val))
                    elif work_mol.HasProp("Cluster_ID"):
                        work_mol.ClearProp("Cluster_ID")
                writer.write(work_mol, confId=cid)
                written += 1
        return written

    if path_str.lower().endswith(".gz"):
        with gzip.open(path_str, "wt", encoding="utf-8") as fh:
            writer = Chem.SDWriter(fh)
            try:
                return _emit_all(writer)
            finally:
                writer.close()

    writer = Chem.SDWriter(path_str)
    try:
        return _emit_all(writer)
    finally:
        writer.close()
