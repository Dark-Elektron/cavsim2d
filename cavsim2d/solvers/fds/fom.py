"""The full-order model of the frequency-domain solver.

One model is one mesh and one azimuthal order ``m``. Its matrices are those of the
eigenmode solver (:meth:`NGSolveMEVP._build_system`, the product space
``HCurl(p) x H1(p + 1)`` with ``v = r E_phi``), scaled to SI and to the whole body of
revolution as in cavsim3d (theory section 2):

    K = (2 pi / nu_m) / mu0 * stiff,     M - jD = (2 pi / nu_m) eps0 * mass

with ``mass`` weighted by the complex relative permittivity ``eps' - j eps''``. The
port matrix ``B`` holds the normalised pipe modes of every port
(:mod:`~cavsim2d.solvers.fds.ports`). The ports are driven by modal currents, so

    A(w) X = w B,      A(w) = K - w^2 (M - jD),      Z = j B^T X,

and every matrix is independent of frequency: the reduced models, the joined
models and the eigenmodes (``K x = w^2 M x``, every port a magnetic wall) all use
exactly these. ``S`` and ``Y`` follow from ``Z``.

With a beam (:mod:`~cavsim2d.solvers.fds.beam`) the same factorisation solves one
more column, the remainder field of the beam with every port open, and gives the
generalised impedance matrix ``Z~ = [[Z, k_Z], [h_Z, z_oc]]``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from tqdm.auto import tqdm

from ngsolve import H1, HCurl, TaskManager  # type: ignore

from cavsim2d.constants import eps0, mu0
from cavsim2d.solvers.NGSolve.eigen_ngsolve import (DIRICHLET_E, DIRICHLET_PHI, NGSolveMEVP,
                                                    parse_materials)
from cavsim2d.solvers.fds.beam import (BeamData, BeamSetup, VoltageLine,
                                       default_test_radius, vacuum_radius)
from cavsim2d.solvers.fds.modes import mode_table
from cavsim2d.solvers.fds.ports import (Port, azimuthal_factor, check_mode_coverage,
                                        detect_ports, port_labels, port_vectors)
from cavsim2d.solvers.fds.results import SweepResult
from cavsim2d.solvers.fds.rom import ReducedModel
from cavsim2d.utils.printing import info, warning

#: Eigenfrequencies below this [Hz] belong to the static null space of the
#: curl-curl operator (every gradient field), not to the structure.
STATIC_CUTOFF = 1e6


def _to_scipy(mat):
    rows, cols, vals = mat.COO()
    n = mat.height
    return sp.csr_matrix((np.array(vals), (np.array(rows), np.array(cols))), shape=(n, n))


def _to_rect_scipy(mat):
    rows, cols, vals = mat.COO()
    return sp.csr_matrix((np.real(np.array(vals)), (np.array(rows), np.array(cols))),
                         shape=(mat.height, mat.width))


def material_regions(mesh, materials):
    """Mesh regions whose permittivity is not that of vacuum."""
    props = parse_materials(materials)
    have = set(mesh.GetMaterials())
    return [name for name, (re_, im) in props.items()
            if name in have and (re_ != 1.0 or im != 0.0)]


class FullOrderModel:
    """Matrices, sweeps and eigenmodes of one meshed model at azimuthal order *m*.

    Parameters
    ----------
    mesh : ngsolve.Mesh
        A cavsim2d mesh: walls ``PEC``, pipe ends ``PMC`` (the ports), axis ``AXI``.
    m : int
        Azimuthal order.
    mesh_p : int
        HCurl order (the azimuthal unknown has ``p + 1``).
    materials : dict, optional
        ``{region: eps_r}`` or ``{region: {'eps_r', 'tan_delta'}}``.
    n_port_modes : int or dict
        Modes per family (TM and TE) and port, or ``{'TM': n, 'TE': n}``.
    beam : BeamSetup or dict or True, optional
        Add the beam column (see :class:`~cavsim2d.solvers.fds.beam.BeamSetup`).
    """

    def __init__(self, mesh, m=0, mesh_p=3, materials=None, n_port_modes=3,
                 direct_solver='sparsecholesky', beam=None, name='model'):
        self.mesh, self.m, self.p = mesh, int(m), int(mesh_p)
        self.name = name
        self.materials = materials
        self.n_port_modes = n_port_modes
        self.direct_solver = direct_solver
        self.a_phi = azimuthal_factor(self.m)
        self.k_scale = self.a_phi / mu0
        self.m_scale = self.a_phi * eps0

        system = NGSolveMEVP()._build_system(mesh, self.p, self.m, materials=materials,
                                             complex_fes=True)
        self.fes = system['fes']
        self.eps_cf = system['eps_cf']
        self._stiff, self._mass = system['a'], system['b']
        with TaskManager():
            self.fes.Update()
            self._stiff.Assemble()
            self._mass.Assemble()
        self.free = np.array([bool(v) for v in self.fes.FreeDofs()], dtype=bool)

        self.ports = detect_ports(mesh, self.m, n_port_modes)
        self.B = port_vectors(mesh, self.fes, self.ports, self.m)
        self._K = self._M = self._D = None
        self.regions = material_regions(mesh, materials)
        # The line the voltage is read on, for the beam and for the R/Q of the
        # eigenmodes: the axis for m = 0, half the aperture otherwise.
        a_min, _ = vacuum_radius(mesh, self.ports, self.regions)
        r_t = default_test_radius(self.m, a_min)
        self.line = VoltageLine(mesh, self.fes, r_t, self.p) if (self.m == 0 or a_min > 0) else None
        self.beam = None
        if beam is not None and beam is not False:
            self.beam = BeamData(BeamSetup.from_config(beam), mesh, self.fes, self.m,
                                 self.ports, self.p, eps_cf=self.eps_cf,
                                 material_regions=self.regions, line=self.line)
        self.result = None
        self.snapshots = None
        self.rom = None

    # -- matrices -------------------------------------------------------------
    @property
    def ndof(self):
        return self.fes.ndof

    @property
    def labels(self):
        return port_labels(self.ports)

    def _export(self):
        stiff = _to_scipy(self._stiff.mat)
        mass = _to_scipy(self._mass.mat)
        self._K = (self.k_scale * stiff.real).tocsr()
        self._M = (self.m_scale * mass.real).tocsr()
        D = -self.m_scale * mass.imag
        self._D = sp.csr_matrix(D) if abs(D).max() > 0 else None

    @property
    def K(self):
        """Stiffness matrix [1/H], scipy CSR (all dofs)."""
        if self._K is None:
            self._export()
        return self._K

    @property
    def M(self):
        """Mass matrix [F], scipy CSR (all dofs)."""
        if self._K is None:
            self._export()
        return self._M

    @property
    def D(self):
        """Dielectric-loss matrix [F] (``eps' tan_delta``), or None if lossless."""
        if self._K is None:
            self._export()
        return self._D

    @property
    def lossy(self):
        return self.D is not None

    def kernel_basis(self):
        """The discrete null space of the curl: ``G`` (free dofs x potentials), the
        fields ``(grad psi, -m psi)`` (theory section 9.1), with ``K G = 0``.

        Built as in the eigenmode solver's kernel projector, from the gradient of
        the HCurl space's potential space. Only potentials whose field vanishes on
        every Dirichlet dof are kept (for ``m >= 1`` that excludes a nonzero
        potential on the axis, where ``r E_phi = 0`` is imposed), so the field is
        exactly in the free space and exactly curl-free.
        """
        if getattr(self, '_kernel', None) is None:
            # On real twins of the spaces: G depends on the topology only, and the
            # complex embeddings crash NGSolve's CreateSparseMatrix.
            fes_rz = HCurl(self.mesh, order=self.p, dirichlet=DIRICHLET_E)
            fes = fes_rz * H1(self.mesh, order=self.p + 1, dirichlet=DIRICHLET_PHI)
            if fes.ndof != self.fes.ndof:
                raise RuntimeError("the real twin of the finite element space numbers "
                                   "its dofs differently")
            Grz, fes_pot = fes_rz.CreateGradient()
            emb_u, emb_phi = fes.embeddings
            G = _to_rect_scipy((emb_u @ Grz - self.m * emb_phi).CreateSparseMatrix())
            pot_free = np.array([bool(v) for v in fes_pot.FreeDofs()], dtype=bool)
            fixed_rows = sp.diags((~self.free).astype(float))
            touches_fixed = np.asarray(abs(fixed_rows @ G).sum(axis=0)).ravel() > 0
            cols = np.flatnonzero(pot_free & ~touches_fixed)
            self._kernel = G.tocsr()[self.free][:, cols].tocsc()
        return self._kernel

    def system_matrix(self, omega):
        """``A(w) = K - w^2 (M - jD)`` as a new NGSolve matrix.

        A new one each time: writing the values of a matrix that a factorisation
        was built from crashes NGSolve (access violation in ``AsVector``)."""
        # float(): a numpy scalar times an NGSolve vector is broadcast by numpy
        # rather than deferred to NGSolve, and the assignment then crashes.
        w2 = float(omega) ** 2 * float(self.m_scale)
        A = self._stiff.mat.CreateMatrix()
        A.AsVector().data = (float(self.k_scale) * self._stiff.mat.AsVector()
                             - w2 * self._mass.mat.AsVector())
        return A

    # -- sweep ----------------------------------------------------------------
    def solve(self, frequencies, store_snapshots=False, progress=True):
        """Solve at *frequencies* [Hz]; returns (and keeps) a :class:`SweepResult`.

        *store_snapshots* keeps the free part of every solution, which
        :meth:`reduce` uses as its snapshots.
        """
        freqs = np.atleast_1d(np.asarray(frequencies, dtype=float))
        if np.any(freqs <= 0):
            raise ValueError("frequencies must be > 0: the curl-curl operator is singular "
                             "at f = 0 (its static null space)")
        missing = check_mode_coverage(self.ports, freqs.max())
        if missing:
            warning(f"{self.name}: port modes that propagate below {freqs.max() * 1e-6:.0f} "
                    f"MHz are not carried, so they see a magnetic wall: {missing}. "
                    "Raise n_port_modes.")
        n_pm = self.B.shape[1]
        nf = len(freqs)
        Z = np.zeros((nf, n_pm, n_pm), dtype=complex)
        beam = self.beam
        if beam is not None:
            kZ = np.zeros((nf, n_pm), dtype=complex)
            hZ = np.zeros((nf, n_pm), dtype=complex)
            zoc = np.zeros(nf, dtype=complex)
            tau = np.zeros((nf, n_pm), dtype=complex)
        snaps_p, snaps_b = ([], []) if store_snapshots else (None, None)
        rhs = self._stiff.mat.CreateColVector()
        sol = self._stiff.mat.CreateColVector()
        t0 = time.time()
        it = tqdm(freqs, desc=f'{self.name} m={self.m}', disable=not progress, leave=False)
        for i, f in enumerate(it):
            omega = 2 * np.pi * f
            A = self.system_matrix(omega)
            with TaskManager():
                inv = A.Inverse(self.fes.FreeDofs(), inverse=self.direct_solver)
            X = np.zeros((self.ndof, n_pm), dtype=complex)
            for j in range(n_pm):
                rhs.FV().NumPy()[:] = omega * self.B[:, j]
                with TaskManager():
                    sol.data = inv * rhs
                X[:, j] = sol.FV().NumPy()
            Z[i] = 1j * (self.B.T @ X)
            if beam is not None:
                e_s = self._beam_column(omega, A, inv, rhs, sol)
                c = beam.functional(omega)
                kZ[i] = self.B.T @ e_s - beam.port_offsets(omega)
                zoc[i] = c @ e_s
                hZ[i] = 1j * (c @ X)
                tau[i] = beam.tail_coefficients(omega)
                if store_snapshots:
                    snaps_b.append(e_s[self.free])
            if store_snapshots:
                snaps_p.append(X[self.free])
        info(f"{self.name}: m={self.m}, {self.ndof} dofs, {n_pm} port modes, {nf} "
             f"frequencies in {time.time() - t0:.1f} s")
        result = SweepResult(freqs, Z, self.ports, self.m,
                             **({} if beam is None else dict(
                                 k_Z=kZ, h_Z=hZ, z_oc=zoc, tau=tau, beam=beam.summary())),
                             source='fom')
        self.result = result
        if store_snapshots:
            self.snapshots = {'frequencies': freqs, 'ports': np.stack(snaps_p),
                              'beam': None if beam is None else np.stack(snaps_b)}
        return result

    def _beam_column(self, omega, A, inv, rhs, sol):
        """The beam's remainder field ``e_s`` (all dofs) with every port open:
        ``A_ff e_f = f_f - A_fd g``, ``e_s = e_f + g``."""
        g = self.beam.lift(omega)
        load = self.beam.load(omega)
        rhs.FV().NumPy()[:] = g
        with TaskManager():
            sol.data = A * rhs
        r = -sol.FV().NumPy().copy()
        if load is not None:
            r += load
        rhs.FV().NumPy()[:] = r
        with TaskManager():
            sol.data = inv * rhs
        return sol.FV().NumPy().copy() + g

    # -- eigenmodes -----------------------------------------------------------
    def eigenmodes(self, n_modes=10, f_target=None):
        """Resonances with every port a magnetic wall: ``K x = w^2 M x`` on the free
        dofs, the static null space removed (theory section 8). Returns
        ``(frequencies [Hz], vectors (ndof x n))``, sorted, vectors M-normalised.

        *f_target* [Hz] centres the shift-invert; default: half the cutoff of the
        lowest carried port mode, or the last sweep's centre.
        """
        if f_target is None:
            if self.result is not None:
                f_target = float(np.mean(self.result.frequencies))
            else:
                f_target = 0.5 * min(md.cutoff for p in self.ports for md in p.modes)
        Kf = self.K[self.free][:, self.free]
        Mf = self.M[self.free][:, self.free]
        sigma = (2 * np.pi * f_target) ** 2
        n_ask = int(n_modes) + 8
        vals, vecs = spla.eigsh(Kf.tocsc(), k=n_ask, M=Mf.tocsc(), sigma=sigma, which='LM')
        order = np.argsort(vals)
        vals, vecs = vals[order], vecs[:, order]
        f = np.sqrt(np.abs(vals)) / (2 * np.pi)
        keep = (vals > 0) & (f > STATIC_CUTOFF)
        f, vecs = f[keep], vecs[:, keep]
        # nearest n_modes to the target, returned in ascending order
        near = np.sort(np.argsort(np.abs(f - f_target))[:int(n_modes)])
        f, vecs = f[near], vecs[:, near]
        full = np.zeros((self.ndof, len(f)))
        full[self.free] = vecs
        for j in range(len(f)):
            full[:, j] /= np.sqrt(full[:, j] @ (self.M @ full[:, j]))
        return f, full

    def eigenmode_table(self, n_modes=10, f_target=None, beta=1.0):
        """:meth:`eigenmodes` as a DataFrame with the R/Q of each mode."""
        f, vecs = self.eigenmodes(n_modes, f_target)
        ez = None if self.line is None else self.line.P.T @ vecs
        return mode_table(f, ez, self.line, self.m, beta, source='fom')

    # -- reduction ------------------------------------------------------------
    def reduce(self, tol=1e-8, frequencies=None, n_snapshots=None, **kwargs):
        """A :class:`~cavsim2d.solvers.fds.rom.ReducedModel` from this model's
        snapshots (those of the last ``solve(store_snapshots=True)``, or a new sweep
        at *frequencies* / *n_snapshots* points of the last band)."""
        if frequencies is not None or self.snapshots is None:
            if frequencies is None:
                if self.result is None:
                    raise ValueError("no band to reduce over: pass frequencies=")
                lo, hi = self.result.frequencies.min(), self.result.frequencies.max()
                n = int(n_snapshots or 12)
                frequencies = 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos(
                    np.pi * (np.arange(n) + 0.5) / n)[::-1]
            keep = self.result
            self.solve(frequencies, store_snapshots=True, progress=kwargs.get('progress', True))
            self.result = keep if keep is not None else self.result
        self.rom = ReducedModel.from_fom(self, tol=tol, **kwargs)
        return self.rom

    # -- persistence ----------------------------------------------------------
    def save(self, folder, section='global'):
        """Write the frequency-independent matrices and the ports to *folder*, as
        ``K_<section>.npz``, ``M_..``, ``D_..`` (if lossy), ``B_..`` and
        ``model_<section>.json``."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        sp.save_npz(folder / f'K_{section}.npz', self.K.tocsr())
        sp.save_npz(folder / f'M_{section}.npz', self.M.tocsr())
        if self.D is not None:
            sp.save_npz(folder / f'D_{section}.npz', self.D.tocsr())
        np.savez_compressed(folder / f'B_{section}.npz', B=self.B, free=self.free)
        meta = {'name': self.name, 'm': self.m, 'p': self.p, 'ndof': int(self.ndof),
                'n_port_modes': self.n_port_modes,
                'ports': [p.to_dict() for p in self.ports],
                'beam': None if self.beam is None else self.beam.summary()}
        with open(folder / f'model_{section}.json', 'w') as f:
            json.dump(meta, f, indent=2)

    def __repr__(self):
        return (f"FullOrderModel({self.name!r}, m={self.m}, p={self.p}, {self.ndof} dofs, "
                f"ports {[p.name for p in self.ports]}, {self.B.shape[1]} port modes"
                f"{', beam' if self.beam is not None else ''})")


def load_ports(folder, section='global'):
    with open(Path(folder) / f'model_{section}.json') as f:
        return [Port.from_dict(p) for p in json.load(f)['ports']]
