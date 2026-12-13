# Copyright (c) Yi Xia and Dale Gaines II
# Distributed under the terms of the BSD 3-Clause License

"""Diagonal and off-diagonal lattice thermal conductivity: unified kappa from
ShengBTE/FourPhonon scattering rates, and minimum kappa (minikappa) from maximum
scattering rates.
"""

import itertools
from functools import partial
from pathlib import Path

import numpy as np
import phonopy
from phonopy.structure.symmetry import Symmetry, _symmetrize_2nd_rank_tensor

from unifiedkappa.full_group_velocity import FullGroupVelocity
from unifiedkappa.shengbte_analysis import ShengBTEAnalyzer


class UnifiedkappaManager:
    def __init__(
        self,
        phonon,
        mesh=25.0,
        symprec=1e-03,
        shengbte_dir=None,
        n_histogram_bins=50,
        batch_size=1000,
        save_histogram=False,
    ):
        """
        Args:
            phonon (phonopy.Phonopy)
            mesh (float | np.array([3,], dtype=int)): q-point mesh or mesh density
            symprec (float | None): if not None, symprec for determining the symmetry
                of the crystal structure. This will be used to symmetrize the final
                tensors to be invariant with respect to the symmetry operations of
                the crystal structure
            shengbte_dir (str | Path): directory for ShengBTE outputs
            n_histogram_bins (int): if save_histogram is True, the number of
                bins for diagonal and off diagonal components of unifiedkappa
            batch_size (int | None): if not None, batch q-points into batches
                of size batch_size for calculation. This can be useful for
                conserving memory for very dense q-point meshes.
            save_histogram (bool): if True, write files of binned diagonal and
                off diagonal components of unifiedkappa
        """
        self.phonon = phonon
        self.mesh = np.asarray(mesh, dtype=int) if isinstance(mesh, np.ndarray) else mesh
        self.symprec = symprec
        self.shengbte_dir = shengbte_dir
        self.batch_size = batch_size
        self.n_histogram_bins = n_histogram_bins
        self.save_histogram = save_histogram

    def get_mesh_dict(self):
        self.phonon.run_mesh(
            self.mesh,
            with_eigenvectors=False,
            is_gamma_center=True,
            is_time_reversal=False,
            is_mesh_symmetry=False,
        )
        mesh = self.phonon.mesh
        _, group_velocities_full = FullGroupVelocity(self.phonon).run(mesh.qpoints)
        return {
            "qpoints": mesh.qpoints,
            "weights": mesh.weights,
            "frequencies": mesh.frequencies,
            "group_velocities_full": group_velocities_full,
        }

    @staticmethod
    def get_maximum_scattering_rates(freqs, tau_factor):
        """
        Args:
            freqs (np.array[nqpt, nband]): frequencies of each phonon mode in
                units of 2*pi*THz
            tau_factor (float)
                Note: tau_factor=2 corresponds to the assumption from our paper
        Returns:
            Gamma (np.array(nqpt, nband]): scattering rate for each phonon mode
        """
        return np.where(freqs > 0, freqs / (2 * np.pi) * tau_factor, 1e10)

    @staticmethod
    def get_planckian_scattering_rates(freqs, temperature):
        return np.where(freqs > 0, 0.13092 * temperature, 1e10)

    def calculate_unified_kappa(
        self,
        freqs,
        Gamma,
        gvfull,
        temperature=300.0,
        freqcf=0.1,
        filename_prefix=None,
    ):
        """
        Args:
            freqs (np.array[nqpt, nband], dtype=float): phonon frequencies in 2*pi*THz
            Gamma (np.array[nqpt, nband], dtype=float): phonon scattering rates
                in units of ps^(-1)
            gvfull (np.array[nqpt, nband, nband, 3], dtype=complex): full diagonal and
                off-diagonal group velocities in km/s
            temperature (float): temperature in Kelvin
            freqcf (float): cutoff frequency. Any frequency below this value will not
                contribute to the thermal conductivity
            filename_prefix (str): beginning of filename for saving outputs
        """
        # Units
        hbar = 1.054571726470000e-022
        kB = 1.380648813000000e-023

        nqpt, nband = freqs.shape
        volpc = self.phonon.primitive.volume / 1000.0  # Angs^3 to nm^3
        unit_factor = 1e21 * hbar**2 / (kB * temperature**2 * volpc * nqpt)
        beta = hbar / (kB * temperature)

        delta_freq = np.max(freqs + 1e-01) / self.n_histogram_bins
        histogram_kappa_d = np.zeros((self.n_histogram_bins, self.n_histogram_bins, 3, 3))
        histogram_kappa_od = np.zeros(
            (self.n_histogram_bins, self.n_histogram_bins, 3, 3)
        )

        kappaband = np.zeros((nband, nband, 3, 3))
        batch_size = min(nqpt, self.batch_size if self.batch_size else np.inf)
        for start in range(0, nqpt, batch_size):
            stop = min(start + batch_size, nqpt)

            omega_batch = freqs[start:stop]  # (B, nband)
            Gamma_batch = Gamma[start:stop]  # (B, nband)
            fBE = 1.0 / (np.exp(beta * omega_batch) - 1.0)  # (B, nband)

            mask = omega_batch > freqcf  # (B, nband)

            # expand out necessary dimensions for vectorization (B, nband, nband)
            omega1 = omega_batch[:, :, None]  # (B, nband, 1)
            omega2 = omega_batch[:, None, :]  # (B, 1, nband)
            Gamma1 = Gamma_batch[:, :, None]  # (B, nband, 1)
            Gamma2 = Gamma_batch[:, None, :]  # (B, 1, nband)
            fBE1 = fBE[:, :, None]  # (B, nband, 1)
            fBE2 = fBE[:, None, :]  # (B, 1, nband)
            valid = mask[:, :, None] & mask[:, None, :]  # (B, nband, nband)

            num = (
                (omega1 + omega2)
                / 2
                * (fBE1 * (fBE1 + 1) * omega1 + fBE2 * (fBE2 + 1) * omega2)
            )
            den = 4 * (omega1 - omega2) ** 2 + (Gamma1 + Gamma2) ** 2
            prefactor = np.where(
                valid, num / den * (Gamma1 + Gamma2), 0.0
            )  # (B, nband, nband)
            prefactor *= unit_factor

            gv_batch = gvfull[start:stop]  # (B, nband, nband, 3)
            # outer product of gv_ij with gv_ji (but keep the batches)
            tmpv = np.einsum("bijk, bjip -> bijkp", gv_batch, gv_batch)
            tmpv = tmpv.real  # (B, nband, nband, 3, 3)

            # Einstein summation over batches -> (nband, nband, 3, 3)
            kappaband += np.einsum("bij, bijkp -> ijkp", prefactor, tmpv)

            # Gather scattering contributions for histogram
            if not self.save_histogram:
                continue
            for b in range(omega1.shape[0]):
                for i, j in itertools.product(range(nband), range(nband)):
                    k_contrib = tmpv[b, i, j] * prefactor[b, i, j]  # -> (3,3)
                    idx_i = int(omega1[b, i, 0] // delta_freq)
                    idx_j = int(omega2[b, 0, j] // delta_freq)
                    if i == j:
                        histogram_kappa_d[idx_i, idx_j] += k_contrib
                    else:
                        histogram_kappa_od[idx_i, idx_j] += k_contrib

        if self.save_histogram:
            if filename_prefix is None:
                filename_prefix = f"unifiedkappa-{int(temperature)}"
            # row i, column j: modes with frequencies in bins i and j, where bin n
            # spans [n * delta_freq, (n + 1) * delta_freq)
            header = f"delta_freq = {delta_freq:.10g} rad/ps"
            for direction, index in zip(["xx", "yy", "zz"], [0, 1, 2]):
                np.savetxt(
                    f"{filename_prefix}-d_{direction}.txt",
                    histogram_kappa_d[:, :, index, index],
                    header=header,
                )
                np.savetxt(
                    f"{filename_prefix}-od_{direction}.txt",
                    histogram_kappa_od[:, :, index, index],
                    header=header,
                )

        diag_mask = np.eye(nband, dtype=bool)
        kappaD = kappaband[diag_mask].sum(axis=0)
        kappaOD = kappaband[~diag_mask].sum(axis=0)
        kappaF = kappaband.sum(axis=(0, 1))

        if self.symprec is not None:
            ph_symm = Symmetry(
                self.phonon.primitive,
                symprec=self.symprec,
                is_symmetry=True,
            )
            symmetrize_2nd_rank_tensor = partial(
                _symmetrize_2nd_rank_tensor,
                symmetry_operations=ph_symm.pointgroup_operations,
                lattice=self.phonon.primitive.cell,
            )
            kappaD = symmetrize_2nd_rank_tensor(kappaD)
            kappaOD = symmetrize_2nd_rank_tensor(kappaOD)
            kappaF = symmetrize_2nd_rank_tensor(kappaF)

        return kappaD, kappaOD, kappaF

    def run_minikappa(
        self,
        temperatures=[300.0, 600.0, 900.0],
        tau_factors=[2.0],
        output_dir=None,
        verbose=True,
    ):
        def vprint(message, verbose=True):
            if verbose:
                print(message)

        # Mesh
        vprint(f"Running phonon mesh... mesh={self.mesh}", verbose)
        mesh_dict = self.get_mesh_dict()
        freqs = mesh_dict["frequencies"] * 2 * np.pi  # THz -> 2*pi*THz
        gvfull = mesh_dict["group_velocities_full"] / 10.0  # Angs*THz -> nm*THz == km/s

        # kappa
        results = {}
        for temperature in temperatures:
            results[temperature] = {}
            for tau_factor in tau_factors:
                results[temperature][tau_factor] = {}
                vprint(
                    f"Calculating minikappa... T={temperature}K, tau={tau_factor}",
                    verbose,
                )
                Gamma = self.get_maximum_scattering_rates(freqs, tau_factor=tau_factor)
                if output_dir is None:
                    output_dir = Path(".")
                filename_prefix = str(
                    output_dir / f"minikappa-{int(temperature)}-{tau_factor}"
                )
                kappaD, kappaOD, kappaF = self.calculate_unified_kappa(
                    freqs,
                    Gamma,
                    gvfull,
                    temperature=float(temperature),
                    filename_prefix=filename_prefix,
                )
                results[temperature][tau_factor]["D"] = kappaD
                results[temperature][tau_factor]["OD"] = kappaOD
                results[temperature][tau_factor]["F"] = kappaF

                output_filename = f"{filename_prefix}.dat"
                vprint(f"Writing to {output_filename}", verbose)
                title = (
                    f"Minikappa (W/m/K), T = {temperature:g} K, tau_factor = {tau_factor}"
                )
                _write_kappa_file(
                    output_filename, kappaD, kappaOD, kappaF, title, width=14
                )
                kappaD_scalar = np.mean(np.diag(kappaD))
                kappaOD_scalar = np.mean(np.diag(kappaOD))
                kappaF_scalar = np.mean(np.diag(kappaF))

                vprint(
                    "Diagonal part of minimum thermal conductivity: "
                    + f"{kappaD_scalar:.3f} W/m/K",
                    verbose,
                )
                vprint(
                    "Off-diagonal part of minimum thermal conductivity: "
                    + f"{kappaOD_scalar:.3f} W/m/K",
                    verbose,
                )
                vprint(
                    f"Total minimum thermal conductivity: {kappaF_scalar:.3f} W/m/K",
                    verbose,
                )
                vprint("", verbose)
        return results

    def run_unified_kappa(self, verbose=True):
        def vprint(message, verbose=True):
            if verbose:
                print(message)

        if self.shengbte_dir is None:
            raise RuntimeError("shengbte_dir must be set to run unified kappa")

        # Mesh
        vprint(f"Running phonon mesh... mesh={self.mesh}", verbose)
        mesh_dict = self.get_mesh_dict()
        freqs = mesh_dict["frequencies"] * 2 * np.pi  # THz -> 2*pi*THz
        gvfull = mesh_dict["group_velocities_full"] / 10.0  # Angs*THz -> nm*THz == km/s

        # Inject ShengBTE's diagonal group velocities (BTE.v_full) into gvfull
        sbte = ShengBTEAnalyzer(self.shengbte_dir, scattering_rate_cutoff=0.0)
        v_sbte = sbte.group_velocity_fbz  # (nqpt, nband, 3) in nm/ps == km/s
        nband = gvfull.shape[1]
        for n in range(nband):
            gvfull[:, n, n, :] = v_sbte[:, n, :]
        vprint("  Injected ShengBTE BTE.v_full for diagonal group velocities", verbose)

        # kappa
        results = {}
        for temperature in sbte.temperatures:
            results[temperature] = {}
            vprint(
                f"Calculating unified kappa... T={temperature}K",
                verbose,
            )
            Gamma = sbte.rates_rta_fbz[f"{temperature}"]
            filename_prefix = str(self.shengbte_dir / f"T{temperature}K" / "unifiedkappa")
            kappaD, kappaOD, kappaF = self.calculate_unified_kappa(
                freqs,
                Gamma,
                gvfull,
                temperature=temperature,
                filename_prefix=filename_prefix,
            )
            results[temperature]["D"] = kappaD
            results[temperature]["OD"] = kappaOD
            results[temperature]["F"] = kappaF

            output_filename = f"{filename_prefix}.dat"
            vprint(f"Writing to {output_filename}", verbose)
            title = f"Unified kappa (W/m/K), T = {temperature:g} K"
            _write_kappa_file(output_filename, kappaD, kappaOD, kappaF, title, width=15)
            kappaD_scalar = np.mean(np.diag(kappaD))
            kappaOD_scalar = np.mean(np.diag(kappaOD))
            kappaF_scalar = np.mean(np.diag(kappaF))

            vprint(
                "Diagonal part of thermal conductivity: " + f"{kappaD_scalar:.3f} W/m/K",
                verbose,
            )
            vprint(
                "Off-diagonal part of thermal conductivity: "
                + f"{kappaOD_scalar:.3f} W/m/K",
                verbose,
            )
            vprint(
                f"Total thermal conductivity: {kappaF_scalar:.3f} W/m/K",
                verbose,
            )
            vprint("", verbose)
        return results

    @classmethod
    def from_parameters(
        cls,
        poscar_path,
        supercell_matrix,
        primitive_matrix,
        force_constants_filename="FORCE_CONSTANTS",
        **kwargs,
    ):
        """
        Construct UnifiedkappaManager from a set of parameters

        Args:
            poscar_path (str | Path): path to POSCAR file
            supercell_matrix (3x3 array[int]): supercell matrix
            primitive_matrix (3x3 array[float]): primitive matrix
            force_constants_filename (str | Path): path to harmonic force
                constants file
        """
        phonon = phonopy.load(
            supercell_matrix=supercell_matrix,
            primitive_matrix=primitive_matrix,
            unitcell_filename=str(poscar_path),
            force_constants_filename=str(force_constants_filename),
            is_symmetry=False,
        )
        return cls(phonon, **kwargs)

    @classmethod
    def from_control(
        cls,
        shengbte_dir,
        poscar_filename="POSCAR",
        force_constants_filename="FORCE_CONSTANTS_2ND",
        **kwargs,
    ):
        """
        Construct UnifiedkappaManager from a ShengBTE CONTROL file in
        shengbte_dir. This method is preferred as the mesh is matched with
        ngrid from CONTROL.

        Args:
            shengbte_dir (str | Path)
            poscar_filename (str): path to POSCAR filename in shengbte_dir
            force_constants_filename (str): harmonic force constants filename
                in shengbte_dir
        """
        shengbte_dir = Path(shengbte_dir)
        sbte = ShengBTEAnalyzer(shengbte_dir)
        poscar_path = str(shengbte_dir / poscar_filename)
        force_constants_path = str(shengbte_dir / force_constants_filename)

        phonon = phonopy.load(
            supercell_matrix=sbte.scell_matrix,
            primitive_matrix=np.eye(3),
            unitcell_filename=poscar_path,
            force_constants_filename=force_constants_path,
            is_symmetry=False,
        )
        return cls(phonon, mesh=sbte.ngrid, shengbte_dir=shengbte_dir, **kwargs)


def _write_kappa_file(fpath, kappaD, kappaOD, kappaF, title, width):
    """
    Write the diagonal, off-diagonal, and total kappa tensors, one flattened 3x3
    tensor per row. Everything but the numbers is a "#" comment (including the row
    labels, which is why they come last), so np.loadtxt returns a 3x9 array, as for
    files written before the header was added.
    """
    columns = "".join(f"{a + b:>{width}}" for a in "xyz" for b in "xyz")
    with open(fpath, "w") as fw:
        fw.write(f"# {title}\n")
        fw.write("# K_P: diagonal (Peierls), K_C: off-diagonal (coherence), K_T: total\n")
        fw.write(f"#{columns[1:]}\n")
        for label, kappa in [("K_P", kappaD), ("K_C", kappaOD), ("K_T", kappaF)]:
            row = "".join(f"{num:>{width}.8f}" for num in np.round(kappa.flatten(), 8))
            fw.write(f"{row}  # {label}\n")


def read_minikappa_file(fpath, verbose=False):
    minikappa_output = np.loadtxt(fpath)
    kappaD, kappaOD, kappaF = minikappa_output.reshape(3, 3, 3)
    kappaD_scalar = np.mean(np.diag(kappaD))
    kappaOD_scalar = np.mean(np.diag(kappaOD))
    kappaF_scalar = np.mean(np.diag(kappaF))
    if verbose:
        print(f"Diagonal part of thermal conductivity: {kappaD_scalar:.3f} W/m/K")
        print(f"Off-diagonal part of thermal conductivity: {kappaOD_scalar:.3f} W/m/K")
        print(f"Total thermal conductivity: {kappaF_scalar:.3f} W/m/K")
    return kappaD, kappaOD, kappaF
