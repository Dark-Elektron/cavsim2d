"""The frequency-domain namespace, ``cav.fds``.

A staged pipeline, as in cavsim3d: each stage is a real object, persisted in the
cavity's folder, and the next stage is built from it.

    cav.fds.run(...)            full-order model (FOM): matrices, sweep -> Z, S, Y
    cav.fds.reduce(...)         reduced model (ROM) of it
    cav.fds.concatenate()       an Assembly's element ROMs joined into one model

Every stage gives the network matrices of its sweep, ``Z``, ``S`` and ``Y``, with
a beam the generalised ones (``Z~``, ``S~_CSC``, ``S~``, ``Y~``) and the beam
coupling impedance, and the resonances of the model with every port a magnetic
wall (the eigenmode solver's ``'mm'`` problem) or terminated in its pipes.

Folder layout (one folder per azimuthal order)::

    <cavity>/fds/config.json
    <cavity>/fds/<pol>/fom/matrices/{K,M,D,B}_global.npz, model_global.json
    <cavity>/fds/<pol>/fom/z/z_global.npz/.json
    <cavity>/fds/<pol>/fom/rom/matrices/rom_global.npz/.json
    <cavity>/fds/<pol>/fom/rom/z/z_global.npz/.json
    # an Assembly solved per element (strategy='coupled'):
    <cavity>/fds/<pol>/foms/matrices/K_<section>.npz, ...
    <cavity>/fds/<pol>/foms/roms/matrices/rom_<section>.npz/.json
    <cavity>/fds/<pol>/foms/roms/concat/concat.json, z/z_concat.npz/.json

``S`` and ``Y`` are not stored: they follow from ``Z`` exactly.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cavsim2d.analysis.impedance import impedance_frame, impedance_unit
from cavsim2d.constants import c0
from cavsim2d.solvers._shared import _maybe_show, _plot_mode_quantity, _z_axis_label
from cavsim2d.solvers.configs import (_ConfigSampleMixin, _user_config,
                                      DEFAULT_FDS_CONFIG, merge_config)
from cavsim2d.solvers.eigenmode_result import pol_name
from cavsim2d.solvers.fds.concat import concatenate
from cavsim2d.solvers.fds.fom import FullOrderModel
from cavsim2d.solvers.fds.results import SweepResult
from cavsim2d.solvers.fds.rom import ReducedModel
from cavsim2d.solvers.NGSolve.eigen_ngsolve import (NGSolveMEVP, geometry_order, mesh_h_metres,
                                                    parse_polarisations)
from cavsim2d.utils.integrity import (fingerprint_hash, geometry_fingerprint, guard_runs,
                                      notice_tuned_versions, warn_if_stale, write_stamp)
from cavsim2d.utils.printing import info
from cavsim2d.utils.style import house_style

#: Stages, most derived first: what a read uses when no source is named.
STAGES = ('concat', 'rom', 'fom')


def parse_frequencies(spec):
    """Frequencies [Hz] from ``[f_min, f_max, n]`` (MHz, with an integer ``n`` below
    ``f_max``) or a list of frequencies [MHz], taken as given."""
    if spec is None:
        raise ValueError("fds_config['frequencies'] is required: [f_min, f_max, n] in "
                         "MHz, or a list of frequencies in MHz")
    spec = list(np.atleast_1d(spec))
    if (len(spec) == 3 and float(spec[2]).is_integer() and 2 <= spec[2] < spec[1]
            and spec[1] > spec[0]):
        return np.linspace(float(spec[0]), float(spec[1]), int(spec[2])) * 1e6
    return np.asarray(spec, dtype=float) * 1e6


def _is_assembly(cav):
    return hasattr(cav, 'elements') and hasattr(cav, 'offsets')


class FrequencyDomainSolver(_ConfigSampleMixin):
    """Manages ``<cavity>/fds/``: the frequency-domain solver.

    Access
    ------
    - ``cav.fds.run(cfg)``: full-order sweep (``cav.fds.config_sample`` lists the keys)
    - ``cav.fds.reduce(tol=...)`` / ``cav.fds.concatenate()``
    - ``cav.fds.fom`` / ``rom`` / ``concat``: the stage objects
    - ``cav.fds.result(source=...)``: a stage's :class:`SweepResult` (``.Z``, ``.S``,
      ``.Y``, ``.Z_tilde``, ``.S_csc``, ``.S_tilde()``, ``.Y_tilde``)
    - ``cav.fds.impedance(kind)`` / ``plot_impedance()``: the beam coupling impedance
    - ``cav.fds.s_parameters()`` / ``plot_s()``
    - ``cav.fds.eigenmodes(source=..., loaded=...)``
    """

    _config_kind = 'fds'

    def __init__(self, cavity):
        self.cavity = cavity
        self._config = None
        self._foms = {}          # m -> FullOrderModel (or list of them, coupled)
        self._roms = {}          # m -> ReducedModel (or list, coupled)
        self._concat = {}        # m -> ConcatenatedSystem

    # -- folders and config -------------------------------------------------------
    @property
    def folder(self):
        return Path(self.cavity.self_dir) / 'fds'

    def _pol_dir(self, m):
        return self.folder / pol_name(m)

    @property
    def config(self):
        if self._config is None:
            self._config = {}
            if self.cavity.self_dir and (self.folder / 'config.json').exists():
                with open(self.folder / 'config.json') as f:
                    self._config = json.load(f)
        return self._config

    def _pols(self, polarisation=None):
        if polarisation is not None:
            return parse_polarisations(polarisation)
        return parse_polarisations(self.config.get('polarisation', 0))

    def _m(self, polarisation=None):
        return self._pols(polarisation)[0]

    @property
    def coupled(self):
        return self.config.get('strategy') == 'coupled' and _is_assembly(self.cavity)

    # -- full-order run -----------------------------------------------------------
    def run(self, fds_config: dict | None = None, **kwargs) -> FrequencyDomainSolver:
        """Build the full-order model and sweep it.

        The config is merged over :data:`DEFAULT_FDS_CONFIG` and the merged dict is
        what runs and what ``config.json`` records. Keys can be passed as keyword
        arguments, which override the dict. Returns this namespace.
        """
        cfg = merge_config(DEFAULT_FDS_CONFIG, _user_config('fds', fds_config, kwargs))
        freqs = parse_frequencies(cfg['frequencies'])
        cav = self.cavity
        cav._ensure_workspace()
        notice_tuned_versions([cav], 'fds')
        if not guard_runs([cav], 'fds', cfg, title='Frequency domain'):
            return self
        coupled = cfg['strategy'] == 'coupled'
        if coupled and not _is_assembly(cav):
            raise ValueError("strategy='coupled' solves an Assembly element by element; "
                             f"{type(cav).__name__} {cav.name!r} is one model. Use "
                             "strategy='glued'.")
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / 'config.json', 'w') as f:
            json.dump(cfg, f, indent=2, default=str)
        self._config = cfg
        self._foms, self._roms, self._concat = {}, {}, {}
        for m in parse_polarisations(cfg['polarisation']):
            if coupled:
                self._run_coupled(m, cfg, freqs)
            else:
                fom = self._build_fom(cav, m, cfg, cav.name)
                fom.solve(freqs, store_snapshots=bool(cfg['store_snapshots']),
                          progress=cfg['progress'])
                folder = self._pol_dir(m) / 'fom'
                fom.save(folder / 'matrices')
                fom.result.save(folder / 'z' / 'z_global')
                self._foms[m] = fom
        write_stamp(self.folder, cav)
        if cfg.get('reduce'):
            self.reduce(**{'progress': cfg['progress'], **dict(cfg['reduce'])})
            if coupled:
                self.concatenate()
        return self

    def _build_fom(self, cav, m, cfg, name):
        mesh_cfg = cfg.get('mesh_config') or {}
        p = int(mesh_cfg.get('p', 3))
        eig_cfg = {}
        if cfg.get('beampipe_length') is not None:
            eig_cfg['beampipe_length'] = cfg['beampipe_length']
        solver = NGSolveMEVP()
        mesh = solver._build_mesh(cav, mesh_h_metres(mesh_cfg), geometry_order(p),
                                  boundary_conditions=33, eigenmode_config=eig_cfg)
        materials = solver.resolve_materials(cav, {'materials': cfg.get('materials')})
        return FullOrderModel(mesh, m=m, mesh_p=p, materials=materials,
                              n_port_modes=cfg['n_port_modes'],
                              direct_solver=cfg['direct_solver'], beam=cfg.get('beam'),
                              name=name)

    # -- coupled assemblies ---------------------------------------------------------
    def _sections(self):
        """``[(section, element, offset [m])]`` of an Assembly, with the junction
        gaps as pipes, and a map ``section -> first section of the same geometry``."""
        cav = self.cavity
        if any(g for g in cav.gaps):
            raise NotImplementedError(
                "a coupled Assembly with gaps between its elements: add the drifts as "
                "explicit Beampipe elements.")
        offsets = [o * 1e-3 for o in cav.offsets()]
        sections = list(zip(cav.labels, cav.elements, offsets))
        unique, seen = {}, {}
        for label, el, _ in sections:
            key = fingerprint_hash(geometry_fingerprint(el))
            unique[label] = seen.setdefault(key, label)
        return sections, unique

    def _run_coupled(self, m, cfg, freqs):
        sections, unique = self._sections()
        folder = self._pol_dir(m) / 'foms'
        built = {}
        for label, el, _ in sections:
            owner = unique[label]
            if owner in built:
                continue
            fom = self._build_fom(el, m, cfg, label)
            fom.solve(freqs, store_snapshots=True, progress=cfg['progress'])
            fom.save(folder / 'matrices', section=label)
            fom.result.save(folder / 'z' / f'z_{label}')
            built[owner] = fom
        repeats = len(sections) - len(built)
        info(f"{self.cavity.name}: {len(sections)} elements, {len(built)} solved"
             + (f" ({repeats} repeated)" if repeats else ''))
        self._foms[m] = [built[unique[label]] for label, _, _ in sections]
        with open(folder / 'sections.json', 'w') as f:
            json.dump({'sections': [[label, unique[label], off] for label, _, off in sections]},
                      f, indent=2)

    # -- stage objects --------------------------------------------------------------
    @property
    def fom(self):
        """The full-order model of the first polarisation of the run (a list of
        element models for a coupled Assembly)."""
        return self.fom_of()

    def fom_of(self, polarisation=None):
        m = self._m(polarisation)
        if m not in self._foms:
            if not self.config:
                raise ValueError("no frequency-domain run yet: call cav.fds.run(...)")
            # Rebuilt from the cavity: meshing and assembly are cheap in 2D, and the
            # stored sweep is read from disk.
            info(f"{self.cavity.name}: rebuilding the full-order model ({pol_name(m)})")
            if self.coupled:
                sections, unique = self._sections()
                built = {}
                for label, el, _ in sections:
                    if unique[label] not in built:
                        built[unique[label]] = self._build_fom(el, m, self.config, label)
                self._foms[m] = [built[unique[label]] for label, _, _ in sections]
            else:
                fom = self._build_fom(self.cavity, m, self.config, self.cavity.name)
                path = self._pol_dir(m) / 'fom' / 'z' / 'z_global.npz'
                if path.exists():
                    fom.result = SweepResult.load(path)
                self._foms[m] = fom
        return self._foms[m]

    def reduce(self, tol=1e-8, n_snapshots=12, frequencies=None, polarisation=None,
               progress=True):
        """Reduce the full-order model(s) by POD and sweep the result over the run's
        frequencies. *frequencies* [MHz] sets the snapshot frequencies; otherwise
        *n_snapshots* Chebyshev points of the run's band (or the run's own
        snapshots, if it stored them). Returns the ROM (a list for a coupled
        Assembly)."""
        freqs = parse_frequencies(self.config['frequencies'])
        snaps = None if frequencies is None else np.asarray(frequencies, dtype=float) * 1e6
        out = None
        for m in self._pols(polarisation):
            foms = self.fom_of(m)
            if self.coupled:
                _, unique = self._sections()
                roms = {}
                for fom in foms:
                    if fom.name in roms:
                        continue
                    if snaps is None and fom.snapshots is None:
                        snaps_m = _chebyshev(freqs.min(), freqs.max(), n_snapshots)
                    else:
                        snaps_m = snaps
                    rom = fom.reduce(tol=tol, frequencies=snaps_m, progress=progress)
                    rom.save(self._pol_dir(m) / 'foms' / 'roms' / 'matrices', section=fom.name)
                    roms[fom.name] = rom
                self._roms[m] = [roms[f.name] for f in foms]
                out = self._roms[m]
            else:
                fom = foms
                if snaps is None and fom.snapshots is None:
                    snaps_m = _chebyshev(freqs.min(), freqs.max(), n_snapshots)
                else:
                    snaps_m = snaps
                rom = fom.reduce(tol=tol, frequencies=snaps_m, progress=progress)
                folder = self._pol_dir(m) / 'fom' / 'rom'
                rom.save(folder / 'matrices')
                rom.solve(freqs).save(folder / 'z' / 'z_global')
                self._roms[m] = rom
                out = rom
        return out

    @property
    def rom(self):
        """The reduced model of the first polarisation (a list for a coupled
        Assembly)."""
        return self.rom_of()

    def rom_of(self, polarisation=None):
        m = self._m(polarisation)
        if m not in self._roms:
            if self.coupled:
                folder = self._pol_dir(m) / 'foms' / 'roms' / 'matrices'
                sections, unique = self._sections()
                loaded = {}
                for label, _, _ in sections:
                    owner = unique[label]
                    if owner not in loaded:
                        if not (folder / f'rom_{owner}.json').exists():
                            raise ValueError("no reduced models yet: call cav.fds.reduce()")
                        loaded[owner] = ReducedModel.load(folder, section=owner)
                self._roms[m] = [loaded[unique[label]] for label, _, _ in sections]
            else:
                folder = self._pol_dir(m) / 'fom' / 'rom' / 'matrices'
                if not (folder / 'rom_global.json').exists():
                    raise ValueError("no reduced model yet: call cav.fds.reduce()")
                self._roms[m] = ReducedModel.load(folder)
        return self._roms[m]

    def concatenate(self, polarisation=None):
        """Join the element ROMs of a coupled Assembly through their port modes and
        sweep the joined model over the run's frequencies."""
        if not self.coupled:
            raise ValueError("concatenate() joins the elements of an Assembly run with "
                             "strategy='coupled'")
        freqs = parse_frequencies(self.config['frequencies'])
        sections, _ = self._sections()
        out = None
        for m in self._pols(polarisation):
            roms = self.rom_of(m)
            offsets = [off for _, _, off in sections]
            # Chain the element frames exactly onto each other (the assembly
            # offsets place the walls, the ports must meet to round-off).
            chained = [offsets[0]]
            for a, b in zip(roms[:-1], roms[1:]):
                chained.append(chained[-1] + a.ports[-1].z - b.ports[0].z)
            cs = concatenate(roms, offsets=chained, name=f'{self.cavity.name} (concat)')
            folder = self._pol_dir(m) / 'foms' / 'roms' / 'concat'
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / 'concat.json', 'w') as f:
                json.dump({'sections': [s for s, _, _ in sections], 'offsets': chained}, f,
                          indent=2)
            cs.solve(freqs).save(folder / 'z' / 'z_concat')
            self._concat[m] = cs
            out = cs
        return out

    @property
    def concat(self):
        return self.concat_of()

    def concat_of(self, polarisation=None):
        m = self._m(polarisation)
        if m not in self._concat:
            folder = self._pol_dir(m) / 'foms' / 'roms' / 'concat'
            if not (folder / 'concat.json').exists():
                raise ValueError("no joined model yet: call cav.fds.concatenate()")
            with open(folder / 'concat.json') as f:
                meta = json.load(f)
            self._concat[m] = concatenate(self.rom_of(m), offsets=meta['offsets'],
                                          name=f'{self.cavity.name} (concat)')
        return self._concat[m]

    def solve(self, frequencies, source='rom', polarisation=None):
        """Sweep the reduced (``'rom'``) or joined (``'concat'``) model at
        *frequencies* (MHz: a list, or ``[f_min, f_max, n]``). Returns the
        :class:`SweepResult`; nothing is saved. A reduced model is accurate over the
        band it was trained on."""
        freqs = parse_frequencies(frequencies)
        model = self.concat_of(polarisation) if source == 'concat' else self.rom_of(polarisation)
        if isinstance(model, list):
            raise ValueError("a coupled Assembly has element ROMs; sweep source='concat'")
        return model.solve(freqs)

    # -- results --------------------------------------------------------------------
    def _available(self, m):
        base = self._pol_dir(m)
        paths = {'fom': base / 'fom' / 'z' / 'z_global.npz',
                 'rom': base / 'fom' / 'rom' / 'z' / 'z_global.npz',
                 'concat': base / 'foms' / 'roms' / 'concat' / 'z' / 'z_concat.npz'}
        return {k: v for k, v in paths.items() if v.exists()}

    def result(self, source=None, polarisation=None):
        """The :class:`SweepResult` of a stage: ``'fom'``, ``'rom'`` or ``'concat'``
        (default: the most derived one there is). For a coupled Assembly the
        full-order and reduced results are per element; read the joined one."""
        m = self._m(polarisation)
        if not self.cavity.self_dir:
            raise ValueError("the cavity has no workspace")
        warn_if_stale(self.cavity, self.folder, 'The frequency-domain results')
        avail = self._available(m)
        if source is None:
            source = next((s for s in STAGES if s in avail), None)
        if source not in avail:
            raise ValueError(f"no {source or 'frequency-domain'} result for "
                             f"{pol_name(m)}; available: {sorted(avail)}")
        return SweepResult.load(avail[source])

    def impedance(self, kind='longitudinal', source=None, unit='k', tails=True,
                  frequencies=None):
        """The beam coupling impedance with matched ports, in the wakefield
        namespace's columns (``f [MHz]``, ``|Z|``, ``Re(Z)``, ``Im(Z)``), so the two
        overlay directly.

        ``'longitudinal'`` is the monopole's ``Z_par`` [Ohm]; ``'transverse'`` the
        dipole's ``Z_perp = (v / w) Zhat_1`` [Ohm/m]. *tails* adds the closed-form
        pipe tails beyond the ports (theory eq. 8.5), without which the impedance
        above cutoff depends on the length of pipe modelled.

        *frequencies* (MHz: a list, or ``[f_min, f_max, n]``) sweeps the reduced or
        joined model (*source*, default ``'rom'``) at those frequencies instead of
        reading a stored sweep, for example on another solver's frequency grid.
        """
        transverse = str(kind).lower().startswith('trans')
        m = 1 if transverse else 0
        if m not in self._pols(self.config.get('polarisation')):
            raise ValueError(f"the {kind} impedance needs polarisation {pol_name(m)} "
                             "in the run")
        if frequencies is not None:
            res = self.solve(frequencies, source=source or 'rom', polarisation=m)
        else:
            res = self.result(source, polarisation=m)
        if not res.has_beam:
            raise ValueError("the run has no beam: pass beam=True (or a dict)")
        z = -res.matched_beam_voltage(tails=tails)
        if transverse:
            beta = (res.beam or {}).get('setup', {}).get('beta', 1.0)
            z = (beta * c0 / res.omega) * z
        return impedance_frame(res.frequencies * 1e-6, z, unit=unit, transverse=transverse)

    def plot_impedance(self, kind='longitudinal', ax=None, unit='k', source=None,
                       component='abs', tails=True, frequencies=None, show=True, **kwargs):
        """Plot the beam coupling impedance: ``|Z|`` (or ``component='real'`` /
        ``'imag'``) vs f. The same call as ``cav.wakefield.plot_impedance``, in the
        same default unit, so the two overlay without a scale factor. *frequencies*
        sweeps the reduced model there (see :meth:`impedance`)."""
        transverse = str(kind).lower().startswith('trans')
        df = self.impedance(kind, source=source, unit=unit, tails=tails,
                            frequencies=frequencies)
        u = impedance_unit(unit, transverse)
        col = {'abs': f'|Z| [{u}]', 'real': f'Re(Z) [{u}]', 'imag': f'Im(Z) [{u}]'}[component]
        with house_style():
            if ax is None:
                _, ax = plt.subplots(figsize=(8, 4))
            kwargs.setdefault('label', f'{self.cavity.name} (frequency domain)')
            ax.plot(df['f [MHz]'], df[col], **kwargs)
            ax.set_xlabel('f [MHz]')
            ax.set_ylabel(_z_axis_label(unit, transverse, component))
            ax.margins(x=0)
        _maybe_show(show)
        return ax

    def s_parameters(self, source=None, db=False, polarisation=None):
        """The scattering matrix as a table, one column per entry
        (``'S[2(TM01),1(TM01)]'``)."""
        return self.result(source, polarisation).frame('S', db=db)

    def plot_s(self, entries=None, source=None, polarisation=None, ax=None, show=True,
               **kwargs):
        """Plot ``20 log10 |S|`` of *entries* (``[('2(TM01)', '1(TM01)'), ...]``;
        default: every entry from port 1's lowest mode)."""
        res = self.result(source, polarisation)
        labels = res.labels
        if entries is None:
            entries = [(out, labels[0]) for out in labels]
        S = res.S
        prefix = kwargs.pop('label', None)
        with house_style():
            if ax is None:
                _, ax = plt.subplots(figsize=(8, 4))
            for out, inp in entries:
                i, j = labels.index(out), labels.index(inp)
                name = f'S[{out}, {inp}]'
                ax.plot(res.frequencies * 1e-6, 20 * np.log10(np.abs(S[:, i, j]) + 1e-300),
                        label=name if prefix is None else f'{prefix}: {name}', **kwargs)
            ax.set_xlabel('f [MHz]')
            ax.set_ylabel('|S| [dB]')
            ax.legend()
            ax.margins(x=0)
        _maybe_show(show)
        return ax

    def eigenmodes(self, source='rom', loaded=False, polarisation=None, fmin=None,
                   fmax=None, n_modes=10):
        """Resonances of a stage, as a DataFrame with R/Q in the eigenmode solver's
        conventions.

        With every port a magnetic wall (``loaded=False``) these are the eigenmode
        solver's ``boundary_conditions='mm'`` resonances. ``loaded=True`` terminates
        every port mode in its pipe (reduced and joined models), which gives the
        loaded and external Q. *fmin*/*fmax* [MHz] widen the listing beyond the
        training band of a reduced model; *n_modes* is the count for the
        full-order model.
        """
        m = self._m(polarisation)
        lo = None if fmin is None else fmin * 1e6
        hi = None if fmax is None else fmax * 1e6
        if source == 'fom':
            fom = self.fom_of(m)
            if isinstance(fom, list):
                raise ValueError("a coupled Assembly has element models only; use "
                                 "source='concat'")
            if loaded:
                raise ValueError("loaded resonances need a reduced model (source='rom')")
            return fom.eigenmode_table(n_modes=n_modes)
        model = self.rom_of(m) if source == 'rom' else self.concat_of(m)
        if isinstance(model, list):
            raise ValueError("a coupled Assembly has element ROMs; use source='concat'")
        if loaded:
            return model.loaded_resonances(lo, hi)
        return model.eigenmode_table(lo, hi)


    def plot_modes(self, quantity='R/Q', source='rom', polarisation=None, fmin=None,
                   fmax=None, ax=None, label=None, color=None, marker='s', show=True,
                   **kwargs):
        """Each resonance's R/Q or Q against its frequency, one marker per mode.

        The same call as ``cav.eigenmode.plot_modes``, so the two overlay.
        ``quantity='R/Q'`` uses the resonances with every port open (the eigenmode
        solver's ``'mm'`` modes), in its conventions: the linac R/Q of the monopole,
        the transverse ``R/Q_t`` for ``m >= 1``. ``quantity='Q'`` uses the loaded
        resonances, every port mode terminated in its pipe; a trapped mode, whose Q
        is infinite, is drawn as a triangle at the top of the axes. *source* is
        ``'rom'``, ``'concat'`` or ``'fom'`` (R/Q only); *fmin*/*fmax* [MHz] as in
        :meth:`eigenmodes`.
        """
        m = self._m(polarisation)
        loaded = quantity == 'Q'
        table = self.eigenmodes(source=source, loaded=loaded, polarisation=m, fmin=fmin,
                                fmax=fmax)
        if loaded:
            col, ylabel = 'Q_L []', r'$Q$'
        else:
            col = next(c for c in table.columns if c.startswith('R/Q'))
            if m == 0:
                ylabel = r'$R/Q$ [$\Omega$]'
            else:
                unit = r'$\Omega$' + (rf'/m$^{{{2 * (m - 1)}}}$' if m > 1 else '')
                ylabel = rf'$R/Q_t$ [{unit}]'
        with house_style():
            if ax is None:
                _, ax = plt.subplots(figsize=(9, 4.5))
            _plot_mode_quantity(ax, table['f [MHz]'], table[col],
                                label or f'{self.cavity.name} ({source})', ylabel,
                                color=color, marker=marker, **kwargs)
            ax.legend()
        _maybe_show(show)
        return ax


def _chebyshev(lo, hi, n):
    """*n* Chebyshev points of the first kind on ``[lo, hi]``, ascending."""
    k = np.arange(int(n))
    return 0.5 * (lo + hi) - 0.5 * (hi - lo) * np.cos(np.pi * (k + 0.5) / int(n))
